"""Point cloud / ribbon geometry.

Hardware-optimized for Windows laptops with integrated graphics:
- 60fps update model
- Sequential connectivity (t connects to t-1), O(n)
- Rolling buffer + strict pruning (expired points removed)
- Hard cap on active points (default 2000)

Per-point schema is intentionally minimal:
- emission_time_sec (float)
- lifetime_sec (float)
- amplitude (float)
- spectral_color_index (int)
"""

import numpy as np
from typing import Dict, Tuple

try:
    import pyvista as pv  # optional (requires VTK)
except Exception:  # pragma: no cover
    pv = None


class PointCloudGenerator:
    """
    Generates 3D point clouds from audio features with dynamic properties.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize point cloud generator.
        
        Args:
            config: Visualization configuration
        """
        perf = config.get("performance", {})
        viz_pc = config["visualization"]["point_cloud"]

        self.fps = int(perf.get("fps", config["visualization"]["rendering"].get("fps", 60)))
        self.max_points = int(perf.get("max_points", viz_pc.get("max_points", 2000)))
        self.fade_margin_sec = float(perf.get("fade_margin_sec", 0.10))

        # Lifetime model (seconds)
        self.base_lifetime_sec = float(viz_pc.get("base_lifetime_sec", 0.6))
        self.lifetime_amp_scale_sec = float(viz_pc.get("lifetime_amp_scale_sec", 1.2))
        self.emit_threshold = float(viz_pc.get("emit_threshold", 0.10))

        spectral_cfg = config.get("features", {}).get("spectral", {})
        self.band_count = int(spectral_cfg.get("band_count", 4))
        # For the Lucio schema: store a small integer color index.
        self.spectral_color_bands = int(perf.get("spectral_color_bands", 4))

        pitch_cfg = config.get("features", {}).get("pitch", {})
        self.fmin_hz = float(pitch_cfg.get("fmin", 50.0))
        self.fmax_hz = float(pitch_cfg.get("fmax", 8000.0))

        poly_cfg = config.get("features", {}).get("polyphony", {})
        self.max_peaks_per_frame = int(max(1, poly_cfg.get("max_peaks_per_frame", 1)))
        self.min_peak_rel = float(poly_cfg.get("min_peak_rel", 0.35))

        # Precompute frequency band edges for per-peak color indexing.
        sr = float(config.get("audio", {}).get("sample_rate", 22050))
        nyq = float(sr) / 2.0
        lo_hz = 50.0
        hi_hz = max(lo_hz * 1.01, nyq)
        band_count = int(max(2, self.band_count))
        if hi_hz <= lo_hz * 1.02:
            self._band_edges = np.linspace(0.0, nyq, band_count + 1, dtype=np.float32)
        else:
            edges = np.geomspace(lo_hz, hi_hz, band_count + 1).astype(np.float32)
            edges[0] = 0.0
            edges[-1] = nyq
            self._band_edges = edges

        generative_cfg = config.get("generative", {})
        seed = generative_cfg.get("random_seed", None)
        self.rng = np.random.default_rng(seed)

        # Rolling buffer arrays
        self.positions = np.zeros((self.max_points, 3), dtype=np.float32)
        self.emission_time_sec = np.zeros(self.max_points, dtype=np.float32)
        self.lifetime_sec = np.zeros(self.max_points, dtype=np.float32)
        self.amplitude = np.zeros(self.max_points, dtype=np.float32)
        self.spectral_color_index = np.zeros(self.max_points, dtype=np.int16)
        self.active_mask = np.zeros(self.max_points, dtype=bool)

        self.point_cursor = 0
        
    def update(self, features: Dict) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Batch update from a sequence of frames.

        Returns active positions + minimal metadata dict.
        """
        n_frames = int(len(features.get("amplitude", [])))
        if n_frames <= 0:
            return self.get_active()

        # ~100 emissions per call at most
        frame_stride = max(1, n_frames // 100)
        for i in range(0, n_frames, frame_stride):
            self.update_frame(features, i)

        return self.get_active()

    def update_frame(self, features: Dict, frame_idx: int) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Update from a single 60fps frame.

        - Prunes expired points.
        - Optionally emits a new point for this frame.
        - Returns the active ribbon state.
        """
        t = float(self._get_feature_value(features, "time", frame_idx, default=float(frame_idx) / float(max(self.fps, 1))))
        self._prune(t)
        self._maybe_emit(features, frame_idx, t)
        return self.get_active()

    def emit_points_for_frame(self, features: Dict, frame_idx: int, t: float | None = None) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Compute emitted points for a single frame without mutating the rolling buffer.

        Returns (positions Kx3, meta dict) where meta uses the minimal Lucio schema.
        """
        if t is None:
            t = float(self._get_feature_value(features, "time", frame_idx, default=float(frame_idx) / float(max(self.fps, 1))))

        amp = float(self._get_feature_value(features, "amplitude", frame_idx, default=0.0))
        if amp < self.emit_threshold:
            return (
                np.zeros((0, 3), dtype=np.float32),
                {
                    "emission_time_sec": np.zeros(0, dtype=np.float32),
                    "lifetime_sec": np.zeros(0, dtype=np.float32),
                    "amplitude": np.zeros(0, dtype=np.float32),
                    "spectral_color_index": np.zeros(0, dtype=np.int16),
                },
            )

        y = float(
            self._get_feature_value(
                features,
                "timbre_pca_0",
                frame_idx,
                default=self._get_feature_value(features, "timbre_aggregate", frame_idx, default=0.0),
            )
        )
        z = float(self._get_feature_value(features, "timbre_pca_1", frame_idx, default=0.0))

        freqs: list[float] = []
        # Prefer polyphonic peaks if present.
        for i in range(int(self.max_peaks_per_frame)):
            fk = f"peak_freq_hz_{i}"
            mk = f"peak_mag_rel_{i}"
            if fk not in features or mk not in features:
                continue
            f_hz = float(self._get_feature_value(features, fk, frame_idx, default=0.0))
            m_rel = float(self._get_feature_value(features, mk, frame_idx, default=0.0))
            if f_hz <= 0.0 or m_rel < float(self.min_peak_rel):
                continue
            if f_hz < float(self.fmin_hz) or f_hz > float(self.fmax_hz):
                continue
            freqs.append(f_hz)

        # Fallback to monophonic pitch.
        if not freqs:
            pitch = float(self._get_feature_value(features, "pitch", frame_idx, default=0.0))
            if pitch > 0.0:
                freqs = [pitch]

        if not freqs:
            return (
                np.zeros((0, 3), dtype=np.float32),
                {
                    "emission_time_sec": np.zeros(0, dtype=np.float32),
                    "lifetime_sec": np.zeros(0, dtype=np.float32),
                    "amplitude": np.zeros(0, dtype=np.float32),
                    "spectral_color_index": np.zeros(0, dtype=np.int16),
                },
            )

        life = float(self.base_lifetime_sec + self.lifetime_amp_scale_sec * float(np.clip(amp, 0.0, 1.0)))
        n = int(len(freqs))
        pos_out = np.zeros((n, 3), dtype=np.float32)
        emit_t_out = np.full(n, float(t), dtype=np.float32)
        life_out = np.full(n, float(life), dtype=np.float32)
        amp_out = np.full(n, float(np.clip(amp, 0.0, 1.0)), dtype=np.float32)
        cidx_out = np.zeros(n, dtype=np.int16)

        denom = float(max(self.fmax_hz, 1.0))
        for j, f_hz in enumerate(freqs):
            freq_norm = float(np.clip(float(f_hz) / denom, 0.0, 1.0))
            x = (freq_norm - 0.5) * 2.0

            jitter = self.rng.standard_normal(3).astype(np.float32) * 0.02
            if n > 1:
                spread = (float(j) - 0.5 * float(n - 1)) / float(max(n - 1, 1))
                branch_off = np.array([0.0, 0.06 * spread, -0.06 * spread], dtype=np.float32)
            else:
                branch_off = np.zeros(3, dtype=np.float32)

            pos_out[j] = np.array([x, float(y), float(z)], dtype=np.float32) + jitter + branch_off

            band_idx = int(np.digitize(np.array([float(f_hz)], dtype=np.float32), self._band_edges)[0] - 1)
            band_idx = int(np.clip(band_idx, 0, max(1, int(self.band_count)) - 1))
            q = int(np.floor((float(band_idx) / float(max(1, int(self.band_count)))) * float(self.spectral_color_bands)))
            cidx_out[j] = int(np.clip(q, 0, self.spectral_color_bands - 1))

        return (
            pos_out,
            {
                "emission_time_sec": emit_t_out,
                "lifetime_sec": life_out,
                "amplitude": amp_out,
                "spectral_color_index": cidx_out,
            },
        )
    
    def _maybe_emit(self, features: Dict, frame_idx: int, t: float) -> None:
        pos, meta = self.emit_points_for_frame(features, frame_idx, t=t)
        if pos.shape[0] == 0:
            return

        emit_t = np.asarray(meta.get("emission_time_sec", np.zeros(pos.shape[0])), dtype=np.float32)
        life = np.asarray(meta.get("lifetime_sec", np.zeros(pos.shape[0])), dtype=np.float32)
        amp = np.asarray(meta.get("amplitude", np.zeros(pos.shape[0])), dtype=np.float32)
        cidx = np.asarray(meta.get("spectral_color_index", np.zeros(pos.shape[0])), dtype=np.int16)

        for j in range(pos.shape[0]):
            idx = int(self.point_cursor)
            self.positions[idx] = np.asarray(pos[j], dtype=np.float32)
            self.emission_time_sec[idx] = float(emit_t[j])
            self.lifetime_sec[idx] = float(life[j])
            self.amplitude[idx] = float(np.clip(float(amp[j]), 0.0, 1.0))
            self.spectral_color_index[idx] = int(cidx[j])
            self.active_mask[idx] = True
            self.point_cursor = (idx + 1) % self.max_points
    
    def _prune(self, current_time_sec: float) -> None:
        """Strict pruning rule + hard cap enforcement."""
        active = self.active_mask
        if not np.any(active):
            return

        # Expire rule: t > emit + life + fade_margin
        expire_t = self.emission_time_sec + self.lifetime_sec + float(self.fade_margin_sec)
        expired = active & (current_time_sec > expire_t)
        if np.any(expired):
            self.active_mask[expired] = False

        # Hard cap: if active count exceeds max_points (shouldn't, but keep strict)
        active_idx = np.where(self.active_mask)[0]
        if active_idx.shape[0] <= self.max_points:
            return

        # Drop oldest by emission_time
        emit = self.emission_time_sec[active_idx]
        order = np.argsort(emit)
        to_drop = active_idx[order[: active_idx.shape[0] - self.max_points]]
        self.active_mask[to_drop] = False

    def get_active(self) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Return active positions + minimal per-point metadata (Lucio schema)."""
        idx = np.where(self.active_mask)[0]
        if idx.size == 0:
            return np.zeros((0, 3), dtype=np.float32), {
                "emission_time_sec": np.zeros(0, dtype=np.float32),
                "lifetime_sec": np.zeros(0, dtype=np.float32),
                "amplitude": np.zeros(0, dtype=np.float32),
                "spectral_color_index": np.zeros(0, dtype=np.int16),
            }

        # Sequential ribbon wants chronological order.
        order = np.argsort(self.emission_time_sec[idx])
        idx = idx[order]

        meta = {
            "emission_time_sec": self.emission_time_sec[idx].copy(),
            "lifetime_sec": self.lifetime_sec[idx].copy(),
            "amplitude": self.amplitude[idx].copy(),
            "spectral_color_index": self.spectral_color_index[idx].copy(),
        }
        return self.positions[idx].copy(), meta
    
    def _get_feature_value(self, features: Dict, key: str, 
                           index: int, default: float = 0.0) -> float:
        """
        Safely extract feature value at index.
        
        Args:
            features: Feature dictionary
            key: Feature key
            index: Array index
            default: Default value if not found
            
        Returns:
            Feature value
        """
        if key not in features:
            return default
            
        arr = features[key]
        if isinstance(arr, np.ndarray) and len(arr) > index:
            return float(arr[index])
        elif isinstance(arr, (int, float)):
            return float(arr)
        else:
            return default
    
    def clear(self):
        """Clear all points."""
        self.positions.fill(0)
        self.emission_time_sec.fill(0)
        self.lifetime_sec.fill(0)
        self.amplitude.fill(0)
        self.spectral_color_index.fill(0)
        self.active_mask.fill(False)
        self.point_cursor = 0


class PointCloud3DVisualizer:
    """
    PyVista-based 3D point cloud renderer with interactive controls.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize 3D visualizer.
        
        Args:
            config: Visualization configuration
        """
        self.config = config
        self.plotter = None
        self.point_cloud_actor = None
        self.background_color = config['visualization']['rendering']['background_color']
        
    def initialize(self, window_size: Tuple[int, int] = (1920, 1080)):
        """
        Initialize PyVista plotter window.
        
        Args:
            window_size: Window dimensions (width, height)
        """
        if pv is None:
            raise RuntimeError(
                "PyVista/VTK is not available in this environment. "
                "Install optional dependencies (vtk + pyvista) or use the Streamlit/Plotly visualizer."
            )

        self.plotter = pv.Plotter(window_size=window_size)
        self.plotter.set_background(self.background_color)
        
        # Setup camera
        camera_config = self.config['visualization']['camera']
        self.plotter.camera.distance = camera_config['initial_distance']
        
        # Add axes helper
        self.plotter.add_axes()
        
        # Initialize empty point cloud
        self._update_point_cloud(
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            np.zeros(0)
        )
        
        print("🖼️  3D Visualizer initialized")
        
    def update(self, positions: np.ndarray, colors: np.ndarray, sizes: np.ndarray):
        """
        Update point cloud visualization.
        
        Args:
            positions: (N, 3) array of XYZ positions
            colors: (N, 3) array of RGB colors
            sizes: (N,) array of point sizes
        """
        if self.plotter is None:
            self.initialize()
            
        self._update_point_cloud(positions, colors, sizes)
        
    def _update_point_cloud(self, positions: np.ndarray, 
                            colors: np.ndarray, sizes: np.ndarray):
        """
        Internal point cloud update.
        
        Args:
            positions: Point positions
            colors: Point colors
            sizes: Point sizes
        """
        # Remove old actor
        if self.point_cloud_actor is not None:
            self.plotter.remove_actor(self.point_cloud_actor)
            
        if len(positions) == 0:
            return
            
        # Create PyVista point cloud
        cloud = pv.PolyData(positions)
        
        # Add color data
        cloud['colors'] = (colors * 255).astype(np.uint8)
        
        # Add point cloud to scene
        self.point_cloud_actor = self.plotter.add_points(
            cloud,
            scalars='colors',
            rgb=True,
            point_size=np.mean(sizes),
            render_points_as_spheres=True
        )
        
    def render_frame(self):
        """Render single frame (non-blocking)."""
        if self.plotter:
            self.plotter.render()
            
    def show(self, auto_close: bool = False):
        """
        Show interactive window (blocking).
        
        Args:
            auto_close: Close automatically when window is closed
        """
        if self.plotter:
            self.plotter.show(auto_close=auto_close)
            
    def export_screenshot(self, filepath: str):
        """
        Export current view as image.
        
        Args:
            filepath: Output image path
        """
        if self.plotter:
            self.plotter.screenshot(filepath)
            print(f"📸 Screenshot saved: {filepath}")
            
    def close(self):
        """Close visualizer."""
        if self.plotter:
            self.plotter.close()
            self.plotter = None

"""
Point Cloud Visualization Module

Generates and animates 3D point clouds from audio features.
Inspired by Lucio Arese's amplitude-modulated particle systems with lifetime fadeouts.
"""

import numpy as np
from typing import Dict, Optional, Tuple, List
import colorsys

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
        self.max_points = config['visualization']['point_cloud']['max_points']
        self.point_size = config['visualization']['point_cloud']['point_size']
        self.lifetime_frames = config['visualization']['point_cloud']['lifetime_frames']
        self.amplitude_scale = config['visualization']['point_cloud']['amplitude_scale']
        self.color_mode = config['visualization']['point_cloud']['color_mode']

        generative_cfg = config.get('generative', {})
        seed = generative_cfg.get('random_seed', None)
        self.rng = np.random.default_rng(seed)
        
        # Point state arrays
        self.positions = np.zeros((self.max_points, 3), dtype=np.float32)
        self.colors = np.zeros((self.max_points, 3), dtype=np.float32)
        self.sizes = np.zeros(self.max_points, dtype=np.float32)
        self.lifetimes = np.zeros(self.max_points, dtype=np.int32)  # frames remaining
        self.active_mask = np.zeros(self.max_points, dtype=bool)
        
        self.current_frame = 0
        self.point_cursor = 0  # circular buffer position
        
    def update(self, features: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Update point cloud with new audio features.
        
        Args:
            features: Dictionary of extracted audio features
            
        Returns:
            Tuple of (positions, colors, sizes) for active points
        """
        self.current_frame += 1
        
        # Decay existing particles
        self._decay_lifetimes()
        
        # Add new points based on features
        n_frames = len(features.get('amplitude', []))
        
        if n_frames == 0:
            return self._get_active_points()
        
        # Sample frames to avoid overwhelming with points
        frame_stride = max(1, n_frames // 100)  # ~100 new points per update

        for i in range(0, n_frames, frame_stride):
            self.update_frame(features, i)
            
        return self._get_active_points()

    def update_frame(self, features: Dict, frame_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Update point cloud from a single feature frame.

        This is the preferred method for 60fps-style particle lifetimes.
        """
        self.current_frame += 1
        self._decay_lifetimes()
        self._add_point(features, frame_idx)
        return self._get_active_points()
    
    def _add_point(self, features: Dict, frame_idx: int):
        """
        Add a single point from audio frame.
        
        Args:
            features: Feature dictionary
            frame_idx: Frame index in feature arrays
        """
        # Extract frame features
        pitch = self._get_feature_value(features, 'pitch', frame_idx, default=0.0)
        amplitude = self._get_feature_value(features, 'amplitude', frame_idx, default=0.5)
        timbre = self._get_feature_value(features, 'timbre_aggregate', frame_idx, default=0.5)
        onset = self._get_feature_value(features, 'onset_strength', frame_idx, default=0.0)
        
        # Skip very quiet frames
        if amplitude < 0.1:
            return
            
        # Position mapping
        position = self._map_position(
            pitch=pitch,
            timbre=timbre,
            onset=onset,
            frame_idx=frame_idx,
            total_frames=len(features.get('amplitude', [1]))
        )
        
        # Color mapping
        color = self._map_color(
            pitch=pitch,
            timbre=timbre,
            amplitude=amplitude,
            mode=self.color_mode
        )
        
        # Size based on amplitude
        size = self.point_size * (1 + amplitude * self.amplitude_scale)
        
        # Lifetime based on amplitude (louder = lasts longer)
        lifetime = int(self.lifetime_frames * (0.5 + 0.5 * amplitude))
        
        # Write to circular buffer
        idx = self.point_cursor
        self.positions[idx] = position
        self.colors[idx] = color
        self.sizes[idx] = size
        self.lifetimes[idx] = lifetime
        self.active_mask[idx] = True
        
        # Advance cursor
        self.point_cursor = (self.point_cursor + 1) % self.max_points
    
    def _map_position(self, pitch: float, timbre: float, onset: float,
                      frame_idx: int, total_frames: int) -> np.ndarray:
        """
        Map audio features to 3D position.
        
        Args:
            pitch: Pitch value (Hz or normalized)
            timbre: Timbre value (0-1)
            onset: Onset strength (0-1)
            frame_idx: Current frame index
            total_frames: Total number of frames
            
        Returns:
            3D position array [x, y, z]
        """
        # Normalize pitch (assuming 0-8000 Hz range, with 0 = unvoiced)
        if pitch > 0:
            pitch_norm = np.clip(pitch / 8000.0, 0, 1)
        else:
            pitch_norm = 0.5  # center unvoiced
            
        # Map to axes
        x = (pitch_norm - 0.5) * 2  # pitch: -1 to 1
        y = (timbre - 0.5) * 2       # timbre: -1 to 1
        z = (frame_idx / max(total_frames, 1)) * 2 - 1  # time: -1 to 1
        
        # Add onset-based displacement (creates "bursts")
        if onset > 0.5:
            displacement = (onset - 0.5) * 0.3
            angle = float(self.rng.uniform(0, 2 * np.pi))
            x += displacement * np.cos(angle)
            y += displacement * np.sin(angle)
            
        # Add subtle noise for organic feel
        noise = self.rng.standard_normal(3) * 0.05
        
        return np.array([x, y, z], dtype=np.float32) + noise
    
    def _map_color(self, pitch: float, timbre: float, amplitude: float,
                   mode: str = 'pitch') -> np.ndarray:
        """
        Map audio features to RGB color.
        
        Args:
            pitch: Pitch value
            timbre: Timbre value (0-1)
            amplitude: Amplitude value (0-1)
            mode: Color mapping mode ('pitch', 'tone', 'amplitude', 'spectral')
            
        Returns:
            RGB color array [r, g, b] in range [0, 1]
        """
        if mode == 'pitch':
            # Map pitch to hue (low = red, high = blue)
            if pitch > 0:
                pitch_norm = np.clip(pitch / 8000.0, 0, 1)
            else:
                pitch_norm = 0.5
                
            hue = pitch_norm * 0.66  # 0 (red) to 0.66 (blue)
            saturation = 0.8
            value = 0.5 + 0.5 * amplitude
            
        elif mode == 'tone':
            # Map timbre to hue
            hue = timbre * 0.8
            saturation = 0.7
            value = 0.5 + 0.5 * amplitude
            
        elif mode == 'amplitude':
            # Grayscale based on amplitude
            hue = 0
            saturation = 0
            value = amplitude
            
        elif mode == 'spectral':
            # Spectral-like mapping (purple to red)
            hue = 0.75 - timbre * 0.5  # purple to red
            saturation = 0.9
            value = amplitude
            
        else:
            # Default: white
            return np.array([1.0, 1.0, 1.0], dtype=np.float32)
            
        # Convert HSV to RGB
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        
        return np.array([r, g, b], dtype=np.float32)
    
    def _decay_lifetimes(self):
        """Decay lifetimes of existing points and deactivate expired ones."""
        # Decrement lifetimes
        self.lifetimes[self.active_mask] -= 1
        
        # Deactivate expired points
        expired = self.lifetimes <= 0
        self.active_mask[expired] = False
        
        # Apply fadeout to colors and sizes
        for idx in np.where(self.active_mask)[0]:
            fade_factor = self.lifetimes[idx] / self.lifetime_frames
            self.colors[idx] *= fade_factor
            self.sizes[idx] *= (0.5 + 0.5 * fade_factor)
    
    def _get_active_points(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get data for currently active points.
        
        Returns:
            Tuple of (positions, colors, sizes)
        """
        active_indices = self.active_mask
        
        return (
            self.positions[active_indices].copy(),
            self.colors[active_indices].copy(),
            self.sizes[active_indices].copy()
        )
    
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
        self.colors.fill(0)
        self.sizes.fill(0)
        self.lifetimes.fill(0)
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

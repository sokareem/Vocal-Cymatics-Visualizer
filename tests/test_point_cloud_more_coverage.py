import numpy as np


def _minimal_config(**overrides):
    cfg = {
        "visualization": {
            "connectivity": "sequential",
            "point_cloud": {
                "max_points": 256,
                "base_lifetime_sec": 0.05,
                "lifetime_amp_scale_sec": 0.0,
                "emit_threshold": 0.10,
            },
            "rendering": {"fps": 60, "background_color": "black"},
            "camera": {"initial_distance": 5.0},
        },
        "features": {"spectral": {"band_count": 4}},
        "performance": {"spectral_color_bands": 4, "fade_margin_sec": 0.0},
        "generative": {"random_seed": 123},
    }
    def _deep_merge(dst, src):
        for k, v in src.items():
            if k in dst and isinstance(dst[k], dict) and isinstance(v, dict):
                _deep_merge(dst[k], v)
            else:
                dst[k] = v

    for key, value in overrides.items():
        if key in cfg and isinstance(cfg[key], dict) and isinstance(value, dict):
            _deep_merge(cfg[key], value)
        else:
            cfg[key] = value
    return cfg


def test_point_cloud_decay_removes_points_when_silent_frames():
    from modules.point_cloud import PointCloudGenerator

    cfg = _minimal_config()
    pc = PointCloudGenerator(cfg)

    # Emit one point with a short lifetime.
    feats_emit = {
        "time": np.array([0.0], dtype=np.float32),
        "amplitude": np.array([1.0], dtype=np.float32),
        "pitch": np.array([220.0], dtype=np.float32),
        "timbre_aggregate": np.array([0.5], dtype=np.float32),
        "onset_strength": np.array([0.0], dtype=np.float32),
        "spectral_band_index": np.array([2], dtype=np.int32),
    }
    pos, meta = pc.update_frame(feats_emit, frame_idx=0)
    assert pos.shape[0] == 1
    assert meta["amplitude"].shape[0] == 1

    # Then keep feeding silent frames; time advances so pruning expires the point.
    feats_silent = {
        "time": np.array([1.0], dtype=np.float32),
        "amplitude": np.array([0.0], dtype=np.float32),
        "pitch": np.array([0.0], dtype=np.float32),
        "timbre_aggregate": np.array([0.5], dtype=np.float32),
        "onset_strength": np.array([0.0], dtype=np.float32),
        "spectral_band_index": np.array([0], dtype=np.int32),
    }
    pc.update_frame(feats_silent, frame_idx=0)
    pos2, meta2 = pc.get_active()
    assert pos2.shape[0] == 0
    assert meta2["amplitude"].shape[0] == 0


def test_point_cloud_update_stride_and_frequency_band_color_mode():
    from modules.point_cloud import PointCloudGenerator

    cfg = _minimal_config()
    pc = PointCloudGenerator(cfg)

    n = 200
    feats = {
        "time": np.linspace(0.0, 1.0, n, dtype=np.float32),
        "amplitude": np.ones(n, dtype=np.float32) * 0.8,
        "pitch": np.linspace(200.0, 600.0, n, dtype=np.float32),
        "timbre_aggregate": np.ones(n, dtype=np.float32) * 0.4,
        "onset_strength": np.zeros(n, dtype=np.float32),
        "spectral_band_index": (np.arange(n) % 6).astype(np.int32),
    }

    pos, meta = pc.update(feats)
    assert pos.shape[0] > 0
    assert meta["amplitude"].shape[0] == pos.shape[0]


def test_point_cloud_visualizer_runs_with_dummy_pyvista(monkeypatch, tmp_path):
    # Exercise PointCloud3DVisualizer without real vtk/pyvista.
    import modules.point_cloud as pc_module
    from modules.point_cloud import PointCloud3DVisualizer

    class _DummyCamera:
        def __init__(self):
            self.distance = 0.0

    class _DummyPlotter:
        def __init__(self, window_size=(0, 0)):
            self.window_size = window_size
            self.camera = _DummyCamera()
            self._actors = []
            self._closed = False

        def set_background(self, _c):
            return None

        def add_axes(self):
            return None

        def add_points(self, cloud, scalars=None, rgb=False, point_size=1.0, render_points_as_spheres=False):
            actor = {"cloud": cloud, "scalars": scalars, "rgb": rgb, "point_size": point_size}
            self._actors.append(actor)
            return actor

        def remove_actor(self, actor):
            if actor in self._actors:
                self._actors.remove(actor)

        def render(self):
            return None

        def show(self, auto_close=False):
            return None

        def screenshot(self, filepath):
            # Write a tiny marker file
            with open(filepath, "wb") as f:
                f.write(b"x")

        def close(self):
            self._closed = True

    class _DummyPolyData:
        def __init__(self, positions):
            self.positions = np.asarray(positions)
            self._data = {}

        def __setitem__(self, key, value):
            self._data[key] = value

    class _DummyPV:
        Plotter = _DummyPlotter
        PolyData = _DummyPolyData

    monkeypatch.setattr(pc_module, "pv", _DummyPV)

    cfg = _minimal_config()
    vis = PointCloud3DVisualizer(cfg)
    vis.initialize(window_size=(320, 240))

    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    colors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    sizes = np.array([2.0, 3.0], dtype=np.float32)
    vis.update(positions, colors, sizes)
    vis.render_frame()

    out = tmp_path / "shot.png"
    vis.export_screenshot(str(out))
    assert out.exists()

    vis.close()

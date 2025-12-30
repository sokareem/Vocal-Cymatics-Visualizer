import numpy as np

from modules.plotly_dashboards import (
    make_feature_space_3d,
    make_timeseries_figure,
    make_vocal_signature_radar,
)


def test_vocal_signature_radar_builds():
    n = 50
    features = {
        "time": np.linspace(0, 1, n, dtype=np.float32),
        "amplitude": np.linspace(0, 1, n, dtype=np.float32),
        "onset_strength": np.abs(np.sin(np.linspace(0, 6, n))).astype(np.float32),
        "spectral_entropy": np.clip(np.random.rand(n).astype(np.float32), 0, 1),
        "spectral_skewness": np.random.randn(n).astype(np.float32),
        "spectral_flatness": np.clip(np.random.rand(n).astype(np.float32), 0, 1),
        "spectral_slope": np.random.randn(n).astype(np.float32),
        "spectral_centroid": np.clip(np.random.rand(n).astype(np.float32), 0, 1),
        "spectral_spread": np.abs(np.random.randn(n)).astype(np.float32),
        "spectral_crest": (1 + np.random.rand(n)).astype(np.float32),
    }

    fig = make_vocal_signature_radar(features, title="sig")
    assert fig.data


def test_timeseries_figure_builds_with_time_alignment():
    n = 30
    features = {
        "time": np.linspace(0, 2, n, dtype=np.float32),
        "pitch": np.linspace(100, 200, n, dtype=np.float32),
        "amplitude": np.linspace(0, 1, n, dtype=np.float32),
    }
    fig = make_timeseries_figure(features, ["pitch", "amplitude"], title="ts")
    assert len(fig.data) == 2


def test_feature_space_3d_builds():
    n = 25
    features = {
        "x": np.linspace(0, 1, n, dtype=np.float32),
        "y": np.linspace(1, 0, n, dtype=np.float32),
        "z": np.sin(np.linspace(0, 3, n)).astype(np.float32),
        "c": np.linspace(0, 1, n, dtype=np.float32),
    }

    fig = make_feature_space_3d(features, x_key="x", y_key="y", z_key="z", color_key="c", title="space")
    assert fig.data


def test_dashboard_errors_are_raised_for_insufficient_data():
    # Radar should fail when no usable axes exist
    try:
        make_vocal_signature_radar({"time": np.array([0.0], dtype=np.float32)}, title="x")
        assert False, "expected ValueError"
    except ValueError:
        pass

    # Feature space should fail with too few points
    features = {"x": np.array([0.0], dtype=np.float32), "y": np.array([0.0], dtype=np.float32), "z": np.array([0.0], dtype=np.float32)}
    try:
        make_feature_space_3d(features, x_key="x", y_key="y", z_key="z", color_key="x", title="x")
        assert False, "expected ValueError"
    except ValueError:
        pass

import numpy as np

from modules.feature_resampling import resample_features_to_fps


def test_resample_features_to_fps_aligns_lengths():
    # Simulate a 1.0s clip with 10 analysis frames.
    src_t = np.linspace(0.0, 1.0, 10, dtype=np.float32)
    features = {
        "time": src_t,
        "duration": 1.0,
        "amplitude": np.linspace(0.0, 1.0, 10, dtype=np.float32),
        "pitch": np.linspace(100.0, 200.0, 10, dtype=np.float32),
        "mfcc": np.random.randn(13, 10).astype(np.float32),
    }

    out = resample_features_to_fps(features, fps=50)
    assert "time" in out
    assert "amplitude" in out
    assert "pitch" in out
    assert "mfcc" in out

    n = out["time"].shape[0]
    assert n == 50
    assert out["amplitude"].shape[0] == n
    assert out["pitch"].shape[0] == n
    assert out["mfcc"].shape[1] == n

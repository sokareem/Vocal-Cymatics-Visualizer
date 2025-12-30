import numpy as np

from modules.feature_extraction import AudioFeatureExtractor, AudioPreprocessor
from utils.config import load_config


def test_audio_preprocessor_normalize_loudness_no_crash_and_bounds():
    y = (np.random.randn(22050).astype(np.float32) * 0.01)
    y2 = AudioPreprocessor.normalize_loudness(y, target_db=-15.0)
    assert y2.shape == y.shape
    assert np.max(np.abs(y2)) <= 1.0 + 1e-6


def test_audio_preprocessor_enhance_frequency_range_returns_normalized():
    config = load_config("config.yaml")
    sr = int(config["audio"]["sample_rate"])
    t = np.arange(sr, dtype=np.float32) / sr
    y = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

    y2 = AudioPreprocessor.enhance_frequency_range(y, sr, freq_min=200.0, freq_max=2000.0, gain=1.5)
    assert y2.shape == y.shape
    assert np.max(np.abs(y2)) <= 1.0 + 1e-6


def test_extract_feature_windows_produces_vectors():
    config = load_config("config.yaml")
    sr = int(config["audio"]["sample_rate"])
    t = np.arange(int(sr * 1.2), dtype=np.float32) / sr
    y = (0.1 * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32)

    ex = AudioFeatureExtractor(config)
    windows = ex.extract_feature_windows(y, sr, window_duration=0.2)
    assert len(windows) >= 3
    for w in windows[:2]:
        assert "feature_vector" in w
        assert w["feature_vector"].ndim == 1
        assert w["feature_vector"].size > 10

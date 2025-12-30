import numpy as np

from modules.feature_extraction import AudioFeatureExtractor
from utils.config import load_config


def _sine(sr: int, hz: float, seconds: float) -> np.ndarray:
    t = np.arange(int(sr * seconds), dtype=np.float32) / float(sr)
    return (0.2 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_extract_all_features_shapes_and_ranges():
    config = load_config("config.yaml")
    sr = int(config["audio"]["sample_rate"])

    y = _sine(sr, 440.0, seconds=2.0)
    extractor = AudioFeatureExtractor(config)
    features = extractor.extract_all_features(y, sr)

    # Core keys
    assert "time" in features
    assert "amplitude" in features
    assert "pitch" in features
    assert "onset_strength" in features

    n = len(features["amplitude"])
    assert n > 10
    assert len(features["time"]) == n

    # Spectral extras (added)
    for k in [
        "spectral_entropy",
        "spectral_flatness",
        "spectral_skewness",
        "spectral_slope",
        "spectral_crest",
        "spectral_spread",
        "spectral_band_index",
        "spectral_dominant_freq_hz",
    ]:
        assert k in features

    assert len(features["spectral_entropy"]) == n
    assert np.all((features["amplitude"] >= 0) & (features["amplitude"] <= 1.0 + 1e-6))
    assert np.all((features["spectral_entropy"] >= -1e-3) & (features["spectral_entropy"] <= 1.0 + 1e-3))
    assert np.all((features["spectral_flatness"] >= -1e-3) & (features["spectral_flatness"] <= 1.0 + 1e-3))

    # Dominant band indices must fall in [0, band_count)
    band_count = int(config["features"]["spectral"].get("band_count", 8))
    bi = features["spectral_band_index"]
    assert bi.dtype.kind in {"i", "u"}
    assert int(np.min(bi)) >= 0
    assert int(np.max(bi)) < band_count


def test_pitch_reasonable_for_sine_wave():
    config = load_config("config.yaml")
    sr = int(config["audio"]["sample_rate"])
    y = _sine(sr, 440.0, seconds=3.0)

    extractor = AudioFeatureExtractor(config)
    features = extractor.extract_all_features(y, sr)

    f0 = np.asarray(features["pitch"], dtype=np.float32)
    voiced = f0[f0 > 0]
    assert voiced.size > 5

    med = float(np.median(voiced))
    # Loose tolerance to avoid false failures across platforms/versions.
    assert 400.0 <= med <= 480.0

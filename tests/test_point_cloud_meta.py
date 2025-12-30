import numpy as np

from modules.point_cloud import PointCloudGenerator
from utils.config import load_config


def test_point_cloud_emits_meta_fields_and_aligns():
    config = load_config("config.yaml")
    config["visualization"]["connectivity"] = "sequential"
    config["features"]["spectral"]["band_count"] = 4
    config.setdefault("performance", {})["spectral_color_bands"] = 4

    pc = PointCloudGenerator(config)

    features = {
        "amplitude": np.array([0.9], dtype=np.float32),
        "pitch": np.array([440.0], dtype=np.float32),
        "timbre_aggregate": np.array([0.5], dtype=np.float32),
        "onset_strength": np.array([0.7], dtype=np.float32),
        "spectral_band_index": np.array([3], dtype=np.int32),
        "time": np.array([0.25], dtype=np.float32),
    }

    pos, meta = pc.update_frame(features, 0)

    assert pos.shape[1] == 3
    assert pos.shape[0] == meta["amplitude"].shape[0]

    assert set(meta.keys()) == {"emission_time_sec", "lifetime_sec", "amplitude", "spectral_color_index"}

    assert float(meta["emission_time_sec"][0]) == 0.25
    assert int(meta["spectral_color_index"][0]) in {0, 1, 2, 3}
    assert 0.0 <= float(meta["amplitude"][0]) <= 1.0
    assert float(meta["lifetime_sec"][0]) > 0.0

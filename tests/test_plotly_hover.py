import numpy as np

from modules.plotly_point_cloud import make_animated_point_cloud_figure
from utils.config import load_config


def test_plotly_point_cloud_accepts_meta_and_sets_hovertemplate():
    config = load_config("config.yaml")
    config.setdefault("visualization", {})["connectivity"] = "sequential"

    pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    meta = {
        "emission_time_sec": np.array([0.2], dtype=np.float32),
        "lifetime_sec": np.array([1.0], dtype=np.float32),
        "amplitude": np.array([0.5], dtype=np.float32),
        "spectral_color_index": np.array([2], dtype=np.int16),
    }

    fig = make_animated_point_cloud_figure([(pos, meta)], config=config, title="t", fps=60)

    assert fig.data
    # Ribbon mode renders a line trace + a marker trace; hover is on markers.
    trace = None
    for tr in fig.data:
        if getattr(tr, "hovertemplate", None):
            trace = tr
            break
    assert trace is not None
    # Hovertemplate should be set when meta is present.
    assert trace.hovertemplate is not None
    assert "amp=" in trace.hovertemplate
    assert "emit_t=" in trace.hovertemplate

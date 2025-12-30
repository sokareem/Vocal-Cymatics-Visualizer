from pathlib import Path

import numpy as np
import soundfile as sf

from main import build_offline_animation
from utils.config import load_config


def test_offline_export_writes_html(tmp_path: Path):
    config = load_config("config.yaml")
    sr = int(config["audio"]["sample_rate"])

    # 1.5s sine wave demo
    t = np.arange(int(sr * 1.5), dtype=np.float32) / float(sr)
    y = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)

    audio_path = tmp_path / "demo.wav"
    sf.write(str(audio_path), y, sr)

    out_html = tmp_path / "out.html"
    build_offline_animation(config, str(audio_path), str(out_html))

    assert out_html.exists()
    text = out_html.read_text(encoding="utf-8")
    assert "plotly" in text.lower()

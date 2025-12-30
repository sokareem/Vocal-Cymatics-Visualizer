from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import plotly.io as pio

from modules.audio_input import FileAudioLoader
from modules.feature_extraction import AudioFeatureExtractor
from modules.feature_resampling import add_pca_timbre_features, resample_features_to_fps
from modules.point_cloud import PointCloudGenerator
from modules.plotly_point_cloud import make_animated_point_cloud_figure
from utils.config import load_config


def build_offline_animation(config: dict, audio_path: str, out_html: str) -> None:
    loader = FileAudioLoader(config)

    loop_duration = float(config.get("generative", {}).get("loop_duration", 10.0))
    y, sr = loader.load_audio(audio_path, offset=0.0, duration=loop_duration)

    extractor = AudioFeatureExtractor(config)
    features = extractor.extract_all_features(y, sr)

    fps = int(config["visualization"]["rendering"].get("fps", 60))
    features = resample_features_to_fps(features, fps=fps)
    features = add_pca_timbre_features(features, n_components=2)

    pc = PointCloudGenerator(config)

    n_frames = len(features.get("amplitude", []))
    frames = []
    for i in range(n_frames):
        pos, meta = pc.update_frame(features, i)
        frames.append((pos, meta))

    fig = make_animated_point_cloud_figure(
        frames,
        config=config,
        title=f"Vocal Cymatics — {Path(audio_path).name} (loop≈{loop_duration}s)",
        fps=fps,
    )

    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Copy the audio next to the HTML so it can be played while analyzing the plot.
    # (Autoplay is typically blocked by browsers; we provide controls.)
    audio_src_path = Path(audio_path)
    copied_audio_name = audio_src_path.name
    copied_audio_path = out_path.parent / copied_audio_name
    try:
        if audio_src_path.exists():
            shutil.copy2(audio_src_path, copied_audio_path)
    except Exception:
        # Non-fatal: still write the HTML (plot is usable without audio).
        copied_audio_name = ""

    html = pio.to_html(fig, full_html=True, include_plotlyjs="cdn")
    # Avoid a default browser request for /favicon.ico when viewing via a simple HTTP server.
    # This improves perceived "smoothness" and keeps console noise down in automated checks.
    html = html.replace("<head>", '<head>\n<link rel="icon" href="data:,">', 1)

    if copied_audio_name:
        audio_tag = (
            f"<div style=\"padding:8px 0;\">"
            f"<audio controls preload=\"metadata\" src=\"{copied_audio_name}\" style=\"width:100%;\"></audio>"
            f"</div>"
        )
        html = html.replace("<body>", f"<body>\n{audio_tag}", 1)

    out_path.write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vocal Cymatics Visualizer (offline MVP)")
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    p.add_argument("--file", required=True, help="Audio file path (mp3/wav/etc)")
    p.add_argument("--out", default="output/point_cloud.html", help="Output HTML path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    build_offline_animation(config, args.file, args.out)
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()

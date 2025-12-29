from __future__ import annotations

import argparse
from pathlib import Path

import plotly.io as pio

from modules.audio_input import FileAudioLoader
from modules.feature_extraction import AudioFeatureExtractor
from modules.feature_resampling import resample_features_to_fps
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

    pc = PointCloudGenerator(config)

    n_frames = len(features.get("amplitude", []))
    frames = []
    for i in range(n_frames):
        pos, col, size = pc.update_frame(features, i)
        frames.append((pos, col, size))

    fig = make_animated_point_cloud_figure(
        frames,
        config=config,
        title=f"Vocal Cymatics — {Path(audio_path).name} (loop≈{loop_duration}s)",
        fps=fps,
    )

    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    pio.write_html(fig, file=out_html, auto_open=False, include_plotlyjs="cdn")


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

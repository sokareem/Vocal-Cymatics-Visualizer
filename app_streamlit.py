from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from modules.audio_input import FileAudioLoader, RealtimeAudioInput
from modules.feature_extraction import AudioFeatureExtractor
from modules.feature_resampling import resample_features_to_fps
from modules.point_cloud import PointCloudGenerator
from modules.plotly_dashboards import (
    make_feature_space_3d,
    make_timeseries_figure,
    make_vocal_signature_radar,
)
from modules.plotly_point_cloud import make_animated_point_cloud_figure
from utils.config import load_config


st.set_page_config(page_title="Vocal Cymatics Visualizer", layout="wide")


def _build_offline_frames(config: dict, audio_path: str) -> tuple[list, dict, dict]:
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

    return frames, features, {"fps": fps, "duration": float(features.get("duration", 0.0))}


def main() -> None:
    config = load_config("config.yaml")

    st.title("Vocal Cymatics Visualizer")
    st.caption("Realtime/offline audio → loopable generative 3D point clouds (amplitude + lifetime @ 60fps style).")

    tab_offline, tab_realtime = st.tabs(["Offline (file)", "Realtime (mic)"])

    with tab_offline:
        uploaded = st.file_uploader("Upload an audio file", type=["mp3", "wav", "flac", "ogg", "m4a"])
        if uploaded is None:
            st.info("Upload an MP3/WAV to generate a loopable point-cloud animation.")
            return

        with tempfile.TemporaryDirectory() as td:
            temp_path = Path(td) / uploaded.name
            temp_path.write_bytes(uploaded.getbuffer())

            with st.spinner("Extracting features and building animation..."):
                frames, features, meta = _build_offline_frames(config, str(temp_path))

            col_a, col_b = st.columns([2, 1], gap="large")

            with col_a:
                title = f"Point cloud (loop_duration≈{config.get('generative', {}).get('loop_duration', 10)}s)"
                fig = make_animated_point_cloud_figure(frames, config=config, title=title, fps=int(meta["fps"]))
                st.plotly_chart(fig, use_container_width=True)

            with col_b:
                st.plotly_chart(
                    make_vocal_signature_radar(features, title="Vocal signature"),
                    use_container_width=True,
                )

            st.subheader("Cadence + spectral traces")
            ts1 = make_timeseries_figure(features, ["pitch", "amplitude", "onset_strength"], title="Pitch / amplitude / onset")
            st.plotly_chart(ts1, use_container_width=True)

            ts2 = make_timeseries_figure(
                features,
                [
                    "spectral_entropy",
                    "spectral_flatness",
                    "spectral_skewness",
                    "spectral_slope",
                ],
                title="Spectral entropy / flatness / skewness / slope",
            )
            st.plotly_chart(ts2, use_container_width=True)

            st.subheader("Feature-space 3D views")
            feature_keys = [
                "time",
                "pitch",
                "amplitude",
                "onset_strength",
                "spectral_centroid",
                "spectral_spread",
                "spectral_entropy",
                "spectral_flatness",
                "spectral_skewness",
                "spectral_slope",
                "spectral_crest",
                "spectral_rolloff",
                "spectral_bandwidth",
            ]
            available = [k for k in feature_keys if k in features]
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                x_key = st.selectbox("X", available, index=available.index("spectral_flatness") if "spectral_flatness" in available else 0)
            with c2:
                y_key = st.selectbox("Y", available, index=available.index("spectral_slope") if "spectral_slope" in available else 0)
            with c3:
                z_key = st.selectbox("Z", available, index=available.index("spectral_centroid") if "spectral_centroid" in available else 0)
            with c4:
                color_key = st.selectbox("Color", available, index=available.index("time") if "time" in available else 0)

            try:
                fs = make_feature_space_3d(
                    features,
                    x_key=x_key,
                    y_key=y_key,
                    z_key=z_key,
                    color_key=color_key,
                    title=f"{x_key} / {y_key} / {z_key} space",
                )
                st.plotly_chart(fs, use_container_width=True)
            except Exception as e:
                st.info(f"Not enough data for 3D feature space: {e}")

    with tab_realtime:
        st.warning(
            "Realtime mode is a minimal prototype. "
            "For best results, use a headset mic and keep background noise low."
        )

        start = st.button("Start microphone")
        stop = st.button("Stop")

        if "rt_running" not in st.session_state:
            st.session_state.rt_running = False
        if "rt_pc" not in st.session_state:
            st.session_state.rt_pc = PointCloudGenerator(config)
        if "rt_audio" not in st.session_state:
            st.session_state.rt_audio = []

        placeholder = st.empty()

        def on_audio_chunk(chunk, sr):
            # Keep a short rolling buffer (~2 seconds)
            max_samples = int(2.0 * sr)
            st.session_state.rt_audio.append(chunk)
            joined = b""  # marker to avoid accidental concat in place
            y = None
            try:
                y = __import__("numpy").concatenate(st.session_state.rt_audio)[-max_samples:]
            except Exception:
                return

            extractor = AudioFeatureExtractor(config)
            feats = extractor.extract_all_features(y, sr)

            fps = int(config["visualization"]["rendering"].get("fps", 60))
            feats = resample_features_to_fps(feats, fps=fps)

            # Use only the last frame to update the particle system
            if len(feats.get("amplitude", [])) == 0:
                return

            i = len(feats["amplitude"]) - 1
            pos, col, size = st.session_state.rt_pc.update_frame(feats, i)

            fig = make_animated_point_cloud_figure([(pos, col, size)], config=config, title="Realtime point cloud", fps=fps)
            placeholder.plotly_chart(fig, use_container_width=True)

        if start and not st.session_state.rt_running:
            st.session_state.rt_running = True
            st.session_state.rt_audio = []
            st.session_state.rt_pc.clear()
            st.session_state.rt_stream = RealtimeAudioInput(config, on_audio_chunk)
            st.session_state.rt_stream.start()

        if stop and st.session_state.rt_running:
            st.session_state.rt_running = False
            try:
                st.session_state.rt_stream.stop()
            except Exception:
                pass


if __name__ == "__main__":
    main()

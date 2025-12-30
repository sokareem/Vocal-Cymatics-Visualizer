from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st

try:  # optional but recommended for smooth synced playback
    from streamlit_autorefresh import st_autorefresh
except Exception:  # pragma: no cover
    st_autorefresh = None

from modules.audio_input import FileAudioLoader, RealtimeAudioInput
from modules.feature_extraction import AudioFeatureExtractor
from modules.feature_resampling import add_pca_timbre_features, resample_features_to_fps
from modules.point_cloud import PointCloudGenerator
from modules.plotly_dashboards import (
    make_feature_space_3d,
    make_timeseries_figure,
    make_vocal_signature_radar,
)
from modules.plotly_point_cloud import make_animated_point_cloud_figure
from utils.config import load_config


st.set_page_config(page_title="Vocal Cymatics Visualizer", layout="wide")

def _offline_cache_key(config: dict, filename: str, audio_bytes: bytes) -> str:
    loop_duration = float(config.get("generative", {}).get("loop_duration", 10.0))
    fps = int(config.get("visualization", {}).get("rendering", {}).get("fps", 60))
    perf = config.get("performance", {})
    poly = config.get("features", {}).get("polyphony", {})
    signature = {
        "loop_duration": loop_duration,
        "fps": fps,
        "max_points": int(perf.get("max_points", 2000)),
        "spectral_color_bands": int(perf.get("spectral_color_bands", 4)),
        "polyphony": poly,
    }
    h = hashlib.sha1(audio_bytes).hexdigest()
    return f"{filename}:{h}:{json.dumps(signature, sort_keys=True)}"


def _build_offline_emissions(config: dict, audio_path: str) -> tuple[tuple[np.ndarray, dict], dict, dict]:
    loader = FileAudioLoader(config)

    loop_duration = float(config.get("generative", {}).get("loop_duration", 10.0))
    y, sr = loader.load_audio(audio_path, offset=0.0, duration=loop_duration)

    extractor = AudioFeatureExtractor(config)
    features = extractor.extract_all_features(y, sr)

    fps = int(config["visualization"]["rendering"].get("fps", 60))
    features = resample_features_to_fps(features, fps=fps)
    features = add_pca_timbre_features(features, n_components=2)

    pc = PointCloudGenerator(config)

    n_frames = int(len(features.get("amplitude", [])))
    if n_frames <= 0:
        emissions_pos = np.zeros((0, 3), dtype=np.float32)
        emissions_meta = {
            "emission_time_sec": np.zeros(0, dtype=np.float32),
            "lifetime_sec": np.zeros(0, dtype=np.float32),
            "amplitude": np.zeros(0, dtype=np.float32),
            "spectral_color_index": np.zeros(0, dtype=np.int16),
        }
        return (emissions_pos, emissions_meta), features, {"fps": fps, "duration": float(features.get("duration", 0.0))}

    pos_list: list[np.ndarray] = []
    meta_lists: dict[str, list[np.ndarray]] = {
        "emission_time_sec": [],
        "lifetime_sec": [],
        "amplitude": [],
        "spectral_color_index": [],
    }

    for i in range(n_frames):
        pos_i, meta_i = pc.emit_points_for_frame(features, i)
        if pos_i.shape[0] == 0:
            continue
        pos_list.append(np.asarray(pos_i, dtype=np.float32))
        for k in meta_lists.keys():
            meta_lists[k].append(np.asarray(meta_i.get(k, np.zeros(pos_i.shape[0])), dtype=np.float32 if k != "spectral_color_index" else np.int16))

    if pos_list:
        emissions_pos = np.concatenate(pos_list, axis=0).astype(np.float32)
        emissions_meta = {
            "emission_time_sec": np.concatenate(meta_lists["emission_time_sec"], axis=0).astype(np.float32),
            "lifetime_sec": np.concatenate(meta_lists["lifetime_sec"], axis=0).astype(np.float32),
            "amplitude": np.concatenate(meta_lists["amplitude"], axis=0).astype(np.float32),
            "spectral_color_index": np.concatenate(meta_lists["spectral_color_index"], axis=0).astype(np.int16),
        }
    else:
        emissions_pos = np.zeros((0, 3), dtype=np.float32)
        emissions_meta = {
            "emission_time_sec": np.zeros(0, dtype=np.float32),
            "lifetime_sec": np.zeros(0, dtype=np.float32),
            "amplitude": np.zeros(0, dtype=np.float32),
            "spectral_color_index": np.zeros(0, dtype=np.int16),
        }

    return (emissions_pos, emissions_meta), features, {"fps": fps, "duration": float(features.get("duration", 0.0))}


def main() -> None:
    config = load_config("config.yaml")

    st.title("Vocal Cymatics Visualizer")
    st.caption("Realtime/offline audio → loopable generative 3D point clouds (amplitude + lifetime @ 60fps style).")

    tab_offline, tab_realtime = st.tabs(["Offline (file)", "Realtime (mic)"])

    with tab_offline:
        uploaded = st.file_uploader("Upload an audio file", type=["mp3", "wav", "flac", "ogg", "m4a"])

        uploaded_name: str | None = None
        audio_bytes: bytes | None = None

        if uploaded is not None:
            # Fresh upload: cache bytes so auto-refresh reruns don't drop the file
            audio_bytes = uploaded.getvalue()
            uploaded_name = uploaded.name
            st.session_state["offline_upload"] = {"name": uploaded_name, "bytes": audio_bytes}
        else:
            cached = st.session_state.get("offline_upload")
            if cached:
                uploaded_name = cached.get("name")
                audio_bytes = cached.get("bytes")
                st.caption(f"Using cached upload: {uploaded_name}")
            elif st.session_state.get("offline_emissions") and st.session_state.get("offline_meta"):
                # Fallback: allow reruns to keep showing plots even if uploader resets
                st.caption("Reusing previously extracted features (no file re-upload needed).")
            else:
                st.info("Upload an MP3/WAV to generate a loopable point-cloud animation.")
                return

        # Allow listening while analyzing the visualization (if bytes are available).
        # (Browser may block autoplay; user can press play.)
        if audio_bytes is not None:
            st.audio(audio_bytes)

        cache_key = _offline_cache_key(config, uploaded_name or "", audio_bytes)
        if st.session_state.get("offline_cache_key") != cache_key:
            st.session_state.pop("offline_frames", None)
            st.session_state.pop("offline_emissions", None)
            st.session_state.pop("offline_features", None)
            st.session_state.pop("offline_meta", None)
            st.session_state["offline_cache_key"] = cache_key

        emissions = st.session_state.get("offline_emissions")
        features = st.session_state.get("offline_features")
        meta = st.session_state.get("offline_meta")

        if emissions is None or features is None or meta is None:
            if audio_bytes is None:
                st.error("No audio bytes available to build visualization. Please re-upload a file.")
                st.stop()

            with tempfile.TemporaryDirectory() as td:
                temp_path = Path(td) / (uploaded_name or "uploaded_audio")
                temp_path.write_bytes(audio_bytes or b"")

                with st.spinner("Extracting features and building animation..."):
                    try:
                        emissions, features, meta = _build_offline_emissions(config, str(temp_path))
                    except Exception as e:
                        st.error(
                            "Failed to load/decode this audio file. "
                            "If it's an .m4a from a phone, it may require ffmpeg decoding. "
                            "(This app includes an ffmpeg fallback via imageio-ffmpeg, but DRM/unsupported codecs can still fail.)"
                        )
                        st.exception(e)
                        st.stop()

            st.session_state["offline_emissions"] = emissions
            st.session_state["offline_features"] = features
            st.session_state["offline_meta"] = meta

        # If the audio has leading silence, default the cursor to the first emission.
        try:
            epos, emeta = emissions
            et = np.asarray(emeta.get("emission_time_sec", np.zeros(0)), dtype=np.float32)
            if float(st.session_state.get("cursor_time", 0.0)) <= 0.0 and et.size > 0:
                st.session_state.cursor_time = float(et[0])
                st.session_state.sync_start_wall = time.time() - float(st.session_state.cursor_time) / float(st.session_state.sync_speed)
        except Exception:
            pass

        fps = int(meta["fps"])
        duration = float(meta.get("duration", 0.0))
        if duration <= 0:
            duration = float(config.get("generative", {}).get("loop_duration", 10.0))

        scrub_mode = st.toggle("Scrub mode (sync plots)", value=True)

        # Synced playback cursor (pairs with the audio player above).
        if "cursor_time" not in st.session_state:
            st.session_state.cursor_time = 0.0
        if "sync_playing" not in st.session_state:
            st.session_state.sync_playing = False
        if "sync_start_wall" not in st.session_state:
            st.session_state.sync_start_wall = time.time()
        if "sync_speed" not in st.session_state:
            st.session_state.sync_speed = 1.0
        if "sync_loop" not in st.session_state:
            st.session_state.sync_loop = True

        with st.container():
            st.caption("Press play on the audio player, then use Synced playback to keep all plots aligned to time.")
            c_play, c_pause, c_reset, c_speed, c_loop = st.columns([1, 1, 1, 1.2, 1.1])
            with c_play:
                if st.button("Start synced playback", disabled=(not scrub_mode)):
                    st.session_state.sync_playing = True
                    # Start from the current cursor position.
                    st.session_state.sync_start_wall = time.time() - float(st.session_state.cursor_time) / float(st.session_state.sync_speed)
            with c_pause:
                if st.button("Pause", disabled=(not scrub_mode)):
                    st.session_state.sync_playing = False
            with c_reset:
                if st.button("Reset", disabled=(not scrub_mode)):
                    st.session_state.sync_playing = False
                    st.session_state.cursor_time = 0.0
                    st.session_state.sync_start_wall = time.time()
            with c_speed:
                st.session_state.sync_speed = float(
                    st.selectbox(
                        "Speed",
                        options=[0.5, 1.0, 1.5, 2.0],
                        index=[0.5, 1.0, 1.5, 2.0].index(float(st.session_state.sync_speed)) if float(st.session_state.sync_speed) in [0.5, 1.0, 1.5, 2.0] else 1,
                        disabled=(not scrub_mode),
                    )
                )
            with c_loop:
                st.session_state.sync_loop = bool(st.checkbox("Loop", value=bool(st.session_state.sync_loop), disabled=(not scrub_mode)))

        c_trail, c_refresh = st.columns([1.2, 1.0])
        with c_trail:
            trail_sec = float(
                st.slider(
                    "Trail window (seconds)",
                    min_value=0.25,
                    max_value=4.0,
                    value=1.25,
                    step=0.05,
                    disabled=not scrub_mode,
                )
            )
        with c_refresh:
            refresh_ms = int(
                st.selectbox(
                    "Sync refresh",
                    options=[200, 333, 500, 1000],
                    index=1,
                    disabled=not scrub_mode,
                )
            )

        # Drive cursor forward while playing.
        if scrub_mode and bool(st.session_state.sync_playing):
            elapsed = (time.time() - float(st.session_state.sync_start_wall)) * float(st.session_state.sync_speed)
            if duration > 0:
                if bool(st.session_state.sync_loop):
                    elapsed = float(elapsed % duration)
                else:
                    elapsed = float(min(elapsed, duration))
                    if elapsed >= duration:
                        st.session_state.sync_playing = False
            
            # Snap to step grid to avoid Streamlit warnings
            step_size = float(1.0 / float(max(fps, 1)))
            snapped_time = round(elapsed / step_size) * step_size
            st.session_state.cursor_time = float(np.clip(snapped_time, 0.0, max(0.0, duration)))

            if st_autorefresh is not None:
                st_autorefresh(interval=int(refresh_ms), key="sync_cursor_refresh")
            else:
                st.info("Install streamlit-autorefresh for smooth synced playback.")

        step_size = float(1.0 / float(max(fps, 1)))
        # Ensure value is valid for slider
        slider_value = float(st.session_state.cursor_time)
        slider_value = round(slider_value / step_size) * step_size
        slider_value = float(np.clip(slider_value, 0.0, max(0.0, duration)))

        cursor_time_slider = st.slider(
            "Cursor time (seconds)",
            min_value=0.0,
            max_value=max(0.0, duration),
            value=slider_value,
            step=step_size,
            disabled=(not scrub_mode) or bool(st.session_state.sync_playing),
            key="cursor_time_slider",
        )
        if not bool(st.session_state.sync_playing):
            st.session_state.cursor_time = float(cursor_time_slider)
        cursor_time = float(st.session_state.cursor_time)
        window_sec = st.slider(
            "Signature window (seconds)",
            min_value=0.25,
            max_value=2.0,
            value=0.75,
            step=0.05,
            disabled=not scrub_mode,
        )

        col_a, col_b = st.columns([2, 1], gap="large")

        with col_a:
            title = f"Point cloud (loop_duration≈{config.get('generative', {}).get('loop_duration', 10)}s)"
            emissions_pos, emissions_meta = emissions

            emit_t = np.asarray(emissions_meta.get("emission_time_sec", np.zeros(0)), dtype=np.float32)
            life = np.asarray(emissions_meta.get("lifetime_sec", np.zeros(0)), dtype=np.float32)
            amp = np.asarray(emissions_meta.get("amplitude", np.zeros(0)), dtype=np.float32)
            cidx = np.asarray(emissions_meta.get("spectral_color_index", np.zeros(0)), dtype=np.int16)

            # Alive-at-time filter (+ trail window), computed from compact emission events.
            fade_margin = float(config.get("performance", {}).get("fade_margin_sec", 0.10))
            alive = (emit_t <= float(cursor_time)) & (float(cursor_time) <= (emit_t + life + fade_margin))
            if scrub_mode:
                alive = alive & (emit_t >= float(cursor_time - float(trail_sec)))

            keep_idx = np.where(alive)[0]
            max_points = int(config.get("performance", {}).get("max_points", 2000))
            if keep_idx.size > max_points:
                keep_idx = keep_idx[-max_points:]

            if keep_idx.size > 0:
                pos = np.asarray(emissions_pos, dtype=np.float32)[keep_idx]
                pmeta = {
                    "emission_time_sec": emit_t[keep_idx].astype(np.float32),
                    "lifetime_sec": life[keep_idx].astype(np.float32),
                    "amplitude": amp[keep_idx].astype(np.float32),
                    "spectral_color_index": cidx[keep_idx].astype(np.int16),
                }
                # Emphasize head point so motion is easier to perceive.
                if pmeta["amplitude"].size > 0:
                    pmeta["amplitude"][-1] = float(np.clip(max(float(pmeta["amplitude"][-1]), 1.0), 0.0, 1.0))
                fig = make_animated_point_cloud_figure([(pos, pmeta)], config=config, title=title + f" — t={cursor_time:.2f}s", fps=fps)
            else:
                fig = make_animated_point_cloud_figure([(np.zeros((0, 3), dtype=np.float32), {
                    "emission_time_sec": np.zeros(0, dtype=np.float32),
                    "lifetime_sec": np.zeros(0, dtype=np.float32),
                    "amplitude": np.zeros(0, dtype=np.float32),
                    "spectral_color_index": np.zeros(0, dtype=np.int16),
                })], config=config, title=title + f" — t={cursor_time:.2f}s", fps=fps)
            st.plotly_chart(fig, width="stretch", key="point_cloud_plot")

        with col_b:
            if scrub_mode:
                t0 = float(max(0.0, float(cursor_time) - 0.5 * float(window_sec)))
                t1 = float(min(duration, float(cursor_time) + 0.5 * float(window_sec)))
                radar = make_vocal_signature_radar(features, title="Vocal signature (window)", time_range=(t0, t1))
            else:
                radar = make_vocal_signature_radar(features, title="Vocal signature")
            st.plotly_chart(radar, width="stretch", key="radar_plot")

        st.subheader("Cadence + spectral traces")
        ts1 = make_timeseries_figure(
            features,
            ["pitch", "amplitude", "onset_strength"],
            title="Pitch / amplitude / onset",
            cursor_time=(cursor_time if scrub_mode else None),
        )
        st.plotly_chart(ts1, width="stretch", key="ts1_plot")

        ts2 = make_timeseries_figure(
            features,
            [
                "spectral_entropy",
                "spectral_flatness",
                "spectral_skewness",
                "spectral_slope",
            ],
            title="Spectral entropy / flatness / skewness / slope",
            cursor_time=(cursor_time if scrub_mode else None),
        )
        st.plotly_chart(ts2, width="stretch", key="ts2_plot")

        # This 3D scatter can be expensive to re-render; pause it during synced playback
        # so the time-synced plots (point cloud + radar + traces) stay responsive.
        is_sync_playing = scrub_mode and bool(st.session_state.get("sync_playing", False))
        if is_sync_playing:
            st.caption("Feature-space 3D view paused during synced playback for smoother updates.")
        else:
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
                st.plotly_chart(fs, width="stretch", key="feature_space_plot")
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
            feats = add_pca_timbre_features(feats, n_components=2)

            # Use only the last frame to update the particle system
            if len(feats.get("amplitude", [])) == 0:
                return

            i = len(feats["amplitude"]) - 1
            pos, meta = st.session_state.rt_pc.update_frame(feats, i)

            fig = make_animated_point_cloud_figure([(pos, meta)], config=config, title="Realtime ribbon", fps=fps)
            placeholder.plotly_chart(fig, width="stretch", key="rt_point_cloud")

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

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import plotly.graph_objects as go


@dataclass
class PlotlyPointCloudStyle:
    background_rgb: tuple[float, float, float]


def _rgb01_to_css(rgb01: tuple[float, float, float]) -> str:
    r = int(np.clip(rgb01[0], 0, 1) * 255)
    g = int(np.clip(rgb01[1], 0, 1) * 255)
    b = int(np.clip(rgb01[2], 0, 1) * 255)
    return f"rgb({r},{g},{b})"


def _build_sequential_branch_segments(pos: np.ndarray, emit_t: np.ndarray, fps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build parent-child line segments for sequential (t -> t-1) connectivity.

    Supports multiple points per frame: each point at time t picks a parent from
    the immediately previous time step (closest in X). This creates a tree/branch
    look for chords/harmonics without using a global KNN graph.
    """
    if pos.size == 0 or emit_t.size == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )

    pos = np.asarray(pos, dtype=np.float32)
    emit_t = np.asarray(emit_t, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )

    frame_id = np.round(emit_t * float(max(fps, 1))).astype(np.int32)
    order = np.argsort(frame_id, kind="stable")
    frame_id = frame_id[order]
    pos = pos[order]

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    # Group indices by frame id
    unique_ids = np.unique(frame_id)
    prev_idx: Optional[np.ndarray] = None
    for fid in unique_ids:
        cur_idx = np.where(frame_id == fid)[0]
        if prev_idx is not None and prev_idx.size > 0 and cur_idx.size > 0:
            # For each current point, pick a parent from previous time step (closest in X).
            prev_x = pos[prev_idx, 0]
            for ci in cur_idx:
                px = prev_idx[int(np.argmin(np.abs(prev_x - pos[ci, 0])))]
                xs.extend([float(pos[px, 0]), float(pos[ci, 0]), None])
                ys.extend([float(pos[px, 1]), float(pos[ci, 1]), None])
                zs.extend([float(pos[px, 2]), float(pos[ci, 2]), None])
        prev_idx = cur_idx

    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(zs, dtype=np.float32),
    )


def make_animated_point_cloud_figure(
    frames_xyzrgb: list[tuple],
    config: Dict,
    title: str,
    fps: int,
) -> go.Figure:
    """Build a Plotly 3D animation.

    Supports two frame formats:
    - Legacy point cloud: (positions Nx3, colors Nx3, sizes N[, meta_dict])
    - Ribbon (sequential): (positions Nx3, meta_dict) where meta_dict includes
      amplitude + spectral_color_index (+ emission_time_sec, lifetime_sec)
    """
    bg = tuple(config["visualization"]["rendering"]["background_color"])
    bg_css = _rgb01_to_css((float(bg[0]), float(bg[1]), float(bg[2])))

    if not frames_xyzrgb:
        raise ValueError("No frames provided")

    show_controls = len(frames_xyzrgb) > 1

    connectivity = (
        str(config.get("visualization", {}).get("connectivity", "point_cloud")).lower()
    )
    is_ribbon = connectivity in {"sequential", "ribbon"}

    # Axis labeling: the hardware-optimized ribbon maps
    # X = normalized pitch, Y = timbre_pca_0, Z = timbre_pca_1.
    if is_ribbon:
        x_title = "Pitch (normalized)"
        y_title = "Timbre (PCA 1)"
        z_title = "Timbre (PCA 2)"
    else:
        x_title = "X"
        y_title = "Y"
        z_title = "Z"

    # Optional fixed scene ranges to make motion easier to track.
    fixed_ranges = bool(config.get("visualization", {}).get("point_cloud", {}).get("fixed_axis_ranges", True))
    axis_ranges = None
    if fixed_ranges:
        all_pos = []
        for fr in frames_xyzrgb:
            try:
                p = np.asarray(fr[0], dtype=np.float32)
            except Exception:
                continue
            if p.ndim == 2 and p.shape[1] == 3 and p.shape[0] > 0:
                all_pos.append(p)
        if all_pos:
            stacked = np.concatenate(all_pos, axis=0)
            mins = stacked.min(axis=0)
            maxs = stacked.max(axis=0)
            span = np.maximum(maxs - mins, 1e-6)
            pad = 0.10 * span
            axis_ranges = [
                [float(mins[0] - pad[0]), float(maxs[0] + pad[0])],
                [float(mins[1] - pad[1]), float(maxs[1] + pad[1])],
                [float(mins[2] - pad[2]), float(maxs[2] + pad[2])],
            ]

    first = frames_xyzrgb[0]
    if is_ribbon:
        pos0 = np.asarray(first[0], dtype=np.float32)
        meta0 = first[1] if len(first) > 1 else None
        amp0 = None
        cidx0 = None
        if isinstance(meta0, dict) and pos0.shape[0] > 0:
            amp0 = np.asarray(meta0.get("amplitude", np.ones(pos0.shape[0])), dtype=np.float32)
            cidx0 = np.asarray(meta0.get("spectral_color_index", np.zeros(pos0.shape[0])), dtype=np.float32)
        else:
            amp0 = np.ones(pos0.shape[0], dtype=np.float32)
            cidx0 = np.zeros(pos0.shape[0], dtype=np.float32)

        marker0 = dict(
            size=np.clip(2.0 + 6.0 * amp0, 1.0, 20.0),
            color=cidx0,
            cmin=0,
            cmax=max(1, int(config.get("performance", {}).get("spectral_color_bands", 4)) - 1),
            colorscale=[
                [0.0, "rgb(40,80,255)"],
                [0.33, "rgb(0,220,220)"],
                [0.66, "rgb(255,220,0)"],
                [1.0, "rgb(255,70,70)"],
            ],
            opacity=0.85,
        )
    else:
        pos0, col0, size0 = first[0], first[1], first[2]
        meta0 = first[3] if len(first) >= 4 else None
        marker0 = dict(
            size=np.clip(size0, 1.0, 20.0),
            color=(col0 * 255).astype(np.uint8),
            opacity=0.9,
        )

    custom0 = None
    hovertemplate = None
    if isinstance(meta0, dict) and pos0.shape[0] > 0:
        if is_ribbon:
            amp = np.asarray(meta0.get("amplitude", np.zeros(pos0.shape[0])), dtype=np.float32)
            life = np.asarray(meta0.get("lifetime_sec", np.zeros(pos0.shape[0])), dtype=np.float32)
            emit_t = np.asarray(meta0.get("emission_time_sec", np.zeros(pos0.shape[0])), dtype=np.float32)
            cidx = np.asarray(meta0.get("spectral_color_index", np.zeros(pos0.shape[0])), dtype=np.float32)
            custom0 = np.stack([emit_t, life, amp, cidx], axis=1)
            hovertemplate = (
                "color_band=%{customdata[3]:.0f}<br>"
                "amp=%{customdata[2]:.3f}<br>"
                "life=%{customdata[1]:.2f}s<br>"
                "emit_t=%{customdata[0]:.2f}s"
                "<extra></extra>"
            )
        else:
            amp = np.asarray(meta0.get('amplitude', np.zeros(pos0.shape[0])), dtype=np.float32)
            age_frames = np.asarray(meta0.get('age_frames', np.zeros(pos0.shape[0])), dtype=np.float32)
            lt_frames = np.asarray(meta0.get('lifetime_total_frames', np.ones(pos0.shape[0])), dtype=np.float32)
            emit_t = np.asarray(meta0.get('emission_time_sec', np.zeros(pos0.shape[0])), dtype=np.float32)
            band = np.asarray(meta0.get('spectral_band_index', np.zeros(pos0.shape[0])), dtype=np.int32)
            age_s = age_frames / float(max(fps, 1))
            lt_s = lt_frames / float(max(fps, 1))
            custom0 = np.stack([amp, age_s, lt_s, emit_t, band.astype(np.float32)], axis=1)
            hovertemplate = (
                "band=%{customdata[4]:.0f}<br>"
                "amp=%{customdata[0]:.3f}<br>"
                "age=%{customdata[1]:.2f}s / life=%{customdata[2]:.2f}s<br>"
                "emit_t=%{customdata[3]:.2f}s"
                "<extra></extra>"
            )

    if is_ribbon and isinstance(meta0, dict):
        emit0 = np.asarray(meta0.get("emission_time_sec", np.zeros(pos0.shape[0])), dtype=np.float32)
        lx0, ly0, lz0 = _build_sequential_branch_segments(pos0, emit0, fps=fps)
        line_trace0 = go.Scatter3d(
            x=lx0,
            y=ly0,
            z=lz0,
            mode="lines",
            line=dict(width=2, color="rgba(220,220,220,0.25)"),
            hoverinfo="skip",
        )
        marker_trace0 = go.Scatter3d(
            x=pos0[:, 0],
            y=pos0[:, 1],
            z=pos0[:, 2],
            mode="markers",
            marker=marker0,
            customdata=custom0,
            hovertemplate=hovertemplate,
        )
        data0 = [line_trace0, marker_trace0]
    else:
        trace0 = go.Scatter3d(
            x=pos0[:, 0],
            y=pos0[:, 1],
            z=pos0[:, 2],
            mode=("lines+markers" if is_ribbon else "markers"),
            marker=marker0,
            line=(dict(width=3, color="rgba(220,220,220,0.25)") if is_ribbon else None),
            customdata=custom0,
            hovertemplate=hovertemplate,
        )
        data0 = [trace0]

    fig = go.Figure(
        data=data0,
        layout=go.Layout(
            title=title,
            template="plotly_dark",
            scene=dict(
                xaxis=dict(title=x_title, visible=True, range=(axis_ranges[0] if axis_ranges else None), backgroundcolor="rgba(0,0,0,0)"),
                yaxis=dict(title=y_title, visible=True, range=(axis_ranges[1] if axis_ranges else None), backgroundcolor="rgba(0,0,0,0)"),
                zaxis=dict(title=z_title, visible=True, range=(axis_ranges[2] if axis_ranges else None), backgroundcolor="rgba(0,0,0,0)"),
                bgcolor=bg_css,
            ),
            paper_bgcolor=bg_css,
            plot_bgcolor=bg_css,
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=False,
            updatemenus=(
                [
                    dict(
                        type="buttons",
                        showactive=False,
                        buttons=[
                            dict(
                                label="Play",
                                method="animate",
                                args=[
                                    None,
                                    {
                                        "mode": "immediate",
                                        "frame": {"duration": int(1000 / max(fps, 1)), "redraw": False},
                                        "transition": {"duration": 0},
                                    },
                                ],
                            ),
                            dict(
                                label="Pause",
                                method="animate",
                                args=[[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0}}],
                            ),
                        ],
                    )
                ]
                if show_controls
                else []
            ),
            sliders=(
                [
                    dict(
                        steps=[
                            dict(
                                method="animate",
                                args=[[f"f{i}"], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}],
                                label=str(i),
                            )
                            for i in range(len(frames_xyzrgb))
                        ],
                        active=0,
                        x=0.05,
                        y=0.0,
                        len=0.9,
                    )
                ]
                if show_controls
                else []
            ),
        ),
        frames=[
            (
                go.Frame(
                    name=f"f{i}",
                    data=(
                        [
                            # 0) branch lines
                            go.Scatter3d(
                                x=_build_sequential_branch_segments(
                                    np.asarray(frame[0], dtype=np.float32),
                                    np.asarray(frame[1].get("emission_time_sec", np.zeros(np.asarray(frame[0]).shape[0])), dtype=np.float32)
                                    if len(frame) > 1 and isinstance(frame[1], dict)
                                    else np.zeros(np.asarray(frame[0]).shape[0], dtype=np.float32),
                                    fps=fps,
                                )[0],
                                y=_build_sequential_branch_segments(
                                    np.asarray(frame[0], dtype=np.float32),
                                    np.asarray(frame[1].get("emission_time_sec", np.zeros(np.asarray(frame[0]).shape[0])), dtype=np.float32)
                                    if len(frame) > 1 and isinstance(frame[1], dict)
                                    else np.zeros(np.asarray(frame[0]).shape[0], dtype=np.float32),
                                    fps=fps,
                                )[1],
                                z=_build_sequential_branch_segments(
                                    np.asarray(frame[0], dtype=np.float32),
                                    np.asarray(frame[1].get("emission_time_sec", np.zeros(np.asarray(frame[0]).shape[0])), dtype=np.float32)
                                    if len(frame) > 1 and isinstance(frame[1], dict)
                                    else np.zeros(np.asarray(frame[0]).shape[0], dtype=np.float32),
                                    fps=fps,
                                )[2],
                                mode="lines",
                                line=dict(width=2, color="rgba(220,220,220,0.25)"),
                                hoverinfo="skip",
                            ),
                            # 1) markers with hover
                            go.Scatter3d(
                                x=np.asarray(frame[0], dtype=np.float32)[:, 0],
                                y=np.asarray(frame[0], dtype=np.float32)[:, 1],
                                z=np.asarray(frame[0], dtype=np.float32)[:, 2],
                                mode="markers",
                                marker=dict(
                                    size=np.clip(2.0 + 6.0 * np.asarray(frame[1].get("amplitude", np.ones(np.asarray(frame[0]).shape[0])), dtype=np.float32), 1.0, 20.0),
                                    color=np.asarray(frame[1].get("spectral_color_index", np.zeros(np.asarray(frame[0]).shape[0])), dtype=np.float32),
                                    cmin=0,
                                    cmax=max(1, int(config.get("performance", {}).get("spectral_color_bands", 4)) - 1),
                                    colorscale=[
                                        [0.0, "rgb(40,80,255)"],
                                        [0.33, "rgb(0,220,220)"],
                                        [0.66, "rgb(255,220,0)"],
                                        [1.0, "rgb(255,70,70)"],
                                    ],
                                    opacity=0.85,
                                ),
                                customdata=(
                                    None
                                    if len(frame) < 2 or not isinstance(frame[1], dict)
                                    else np.stack(
                                        [
                                            np.asarray(frame[1].get("emission_time_sec", np.zeros(np.asarray(frame[0]).shape[0])), dtype=np.float32),
                                            np.asarray(frame[1].get("lifetime_sec", np.zeros(np.asarray(frame[0]).shape[0])), dtype=np.float32),
                                            np.asarray(frame[1].get("amplitude", np.zeros(np.asarray(frame[0]).shape[0])), dtype=np.float32),
                                            np.asarray(frame[1].get("spectral_color_index", np.zeros(np.asarray(frame[0]).shape[0])), dtype=np.float32),
                                        ],
                                        axis=1,
                                    )
                                ),
                                hovertemplate=hovertemplate,
                            ),
                        ]
                        if is_ribbon
                        else [
                            go.Scatter3d(
                                x=frame[0][:, 0],
                                y=frame[0][:, 1],
                                z=frame[0][:, 2],
                                mode="markers",
                                marker=dict(
                                    size=np.clip(frame[2], 1.0, 20.0),
                                    color=(frame[1] * 255).astype(np.uint8),
                                    opacity=0.9,
                                ),
                                customdata=(
                                    None
                                    if len(frame) < 4 or not isinstance(frame[3], dict)
                                    else np.stack(
                                        [
                                            np.asarray(frame[3].get('amplitude', np.zeros(frame[0].shape[0])), dtype=np.float32),
                                            np.asarray(frame[3].get('age_frames', np.zeros(frame[0].shape[0])), dtype=np.float32) / float(max(fps, 1)),
                                            np.asarray(frame[3].get('lifetime_total_frames', np.ones(frame[0].shape[0])), dtype=np.float32) / float(max(fps, 1)),
                                            np.asarray(frame[3].get('emission_time_sec', np.zeros(frame[0].shape[0])), dtype=np.float32),
                                            np.asarray(frame[3].get('spectral_band_index', np.zeros(frame[0].shape[0])), dtype=np.float32),
                                        ],
                                        axis=1,
                                    )
                                ),
                                hovertemplate=hovertemplate,
                            )
                        ]
                    ),
                )
            )
            for i, frame in enumerate(frames_xyzrgb)
        ],
    )

    return fig

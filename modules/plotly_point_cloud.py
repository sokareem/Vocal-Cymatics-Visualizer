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


def make_animated_point_cloud_figure(
    frames_xyzrgb: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    config: Dict,
    title: str,
    fps: int,
) -> go.Figure:
    """Build a Plotly 3D scatter animation.

    frames_xyzrgb: list of (positions Nx3, colors Nx3, sizes N)
    """
    bg = tuple(config["visualization"]["rendering"]["background_color"])
    bg_css = _rgb01_to_css((float(bg[0]), float(bg[1]), float(bg[2])))

    if not frames_xyzrgb:
        raise ValueError("No frames provided")

    pos0, col0, size0 = frames_xyzrgb[0]
    marker0 = dict(
        size=np.clip(size0, 1.0, 20.0),
        color=(col0 * 255).astype(np.uint8),
        opacity=0.9,
    )

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=pos0[:, 0],
                y=pos0[:, 1],
                z=pos0[:, 2],
                mode="markers",
                marker=marker0,
            )
        ],
        layout=go.Layout(
            title=title,
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                bgcolor=bg_css,
            ),
            paper_bgcolor=bg_css,
            plot_bgcolor=bg_css,
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=False,
            updatemenus=[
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
                                    "frame": {"duration": int(1000 / max(fps, 1)), "redraw": True},
                                    "fromcurrent": True,
                                    "transition": {"duration": 0},
                                },
                            ],
                        ),
                        dict(
                            label="Pause",
                            method="animate",
                            args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                        ),
                    ],
                )
            ],
            sliders=[
                dict(
                    steps=[
                        dict(method="animate", args=[[f"f{i}"], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}], label=str(i))
                        for i in range(len(frames_xyzrgb))
                    ],
                    active=0,
                    x=0.05,
                    y=0.0,
                    len=0.9,
                )
            ],
        ),
        frames=[
            go.Frame(
                name=f"f{i}",
                data=[
                    go.Scatter3d(
                        x=pos[:, 0],
                        y=pos[:, 1],
                        z=pos[:, 2],
                        mode="markers",
                        marker=dict(
                            size=np.clip(sizes, 1.0, 20.0),
                            color=(cols * 255).astype(np.uint8),
                            opacity=0.9,
                        ),
                    )
                ],
            )
            for i, (pos, cols, sizes) in enumerate(frames_xyzrgb)
        ],
    )

    return fig

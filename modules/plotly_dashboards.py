from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import plotly.graph_objects as go


def make_vocal_signature_radar(
    features: Dict,
    title: str = "Vocal signature",
    time_range: Optional[Tuple[float, float]] = None,
) -> go.Figure:
    """Radar chart summarizing a clip with normalized scalar stats.

    Uses means of selected frame-wise features and scales each axis to [0,1]
    using robust percentiles computed within the clip.
    """

    # Candidate axes (frame-wise arrays)
    # Mapping technical terms to layman terms for better understandability
    axes = [
        ("spectral_entropy", "Complexity (Entropy)"),
        ("spectral_skewness", "Asymmetry (Skew)"),
        ("spectral_flatness", "Noisiness (Flatness)"),
        ("spectral_slope", "Darkness (Slope)"),
        ("spectral_centroid", "Brightness (Centroid)"),
        ("spectral_spread", "Bandwidth (Spread)"),
        ("spectral_crest", "Peakiness (Crest)"),
        ("onset_strength", "Impact (Onset)"),
        ("amplitude", "Loudness (RMS)"),
    ]

    values = []
    labels = []

    t = np.asarray(features.get("time", []), dtype=np.float32)

    def _slice_for_range(arr: np.ndarray) -> np.ndarray:
        if time_range is None:
            return arr
        if t.ndim != 1 or t.size != arr.size:
            return arr
        t0, t1 = float(time_range[0]), float(time_range[1])
        mask = (t >= t0) & (t <= t1)
        if not np.any(mask):
            return arr
        return arr[mask]

    for key, label in axes:
        if key not in features or not isinstance(features[key], np.ndarray):
            continue
        arr = np.asarray(features[key], dtype=np.float32)
        if arr.ndim != 1 or arr.size < 4:
            continue

        arr_window = _slice_for_range(arr)
        if arr_window.ndim != 1 or arr_window.size < 2:
            arr_window = arr

        # Robust normalize within-clip for comparability.
        lo = float(np.percentile(arr, 5))
        hi = float(np.percentile(arr, 95))
        mean = float(np.mean(arr_window))
        if hi - lo < 1e-8:
            norm = 0.5
        else:
            norm = float(np.clip((mean - lo) / (hi - lo), 0.0, 1.0))

        values.append(norm)
        labels.append(label)

    if not values:
        raise ValueError("No suitable features available for radar")

    # Close the polygon
    values.append(values[0])
    labels.append(labels[0])

    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=values,
                theta=labels,
                fill="toself",
                name="signature",
                line_color="#00cc96",
                fillcolor="rgba(0, 204, 150, 0.3)",
            )
        ],
        layout=go.Layout(
            title=title,
            template="plotly_dark",
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], showticklabels=False),
                angularaxis=dict(direction="clockwise"),
            ),
            showlegend=False,
            margin=dict(l=40, r=40, t=40, b=20),
            height=350,
        ),
    )

    return fig


def make_timeseries_figure(
    features: Dict,
    keys: Iterable[str],
    title: str,
    cursor_time: Optional[float] = None,
) -> go.Figure:
    t = np.asarray(features.get("time", []), dtype=np.float32)
    fig = go.Figure()

    for k in keys:
        if k not in features:
            continue
        arr = features[k]
        if not isinstance(arr, np.ndarray):
            continue
        if arr.ndim != 1:
            continue

        x = t if t.size == arr.size else np.arange(arr.size, dtype=np.float32)
        fig.add_trace(go.Scatter(x=x, y=arr, mode="lines", name=k))

    fig.update_layout(
        title=title,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=40, b=20),
        height=260,
        legend=dict(orientation="h", y=1.1),
        xaxis=dict(title="Time (s)"),
    )

    if cursor_time is not None and t.size > 0:
        try:
            fig.add_vline(
                x=float(cursor_time),
                line_width=2,
                line_dash="dot",
                line_color="rgba(255,255,255,0.55)",
            )
        except Exception:
            pass
    return fig


def make_feature_space_3d(features: Dict, x_key: str, y_key: str, z_key: str, color_key: str, title: str) -> go.Figure:
    def _get_1d(k: str) -> np.ndarray:
        v = features.get(k, None)
        if isinstance(v, np.ndarray) and v.ndim == 1:
            return v
        return np.array([], dtype=np.float32)

    x = _get_1d(x_key)
    y = _get_1d(y_key)
    z = _get_1d(z_key)
    c = _get_1d(color_key)

    n = min(x.size, y.size, z.size)
    if n < 5:
        raise ValueError("Not enough points for 3D feature space")

    x = x[:n]
    y = y[:n]
    z = z[:n]
    if c.size >= n:
        c = c[:n]
    else:
        c = np.linspace(0, 1, n, dtype=np.float32)

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers",
                marker=dict(
                    size=3,
                    color=c,
                    colorscale="Turbo",
                    opacity=0.8,
                    showscale=True,
                    colorbar=dict(title=color_key, len=0.8),
                ),
            )
        ]
    )

    fig.update_layout(
        title=title,
        template="plotly_dark",
        scene=dict(
            xaxis=dict(title=x_key, backgroundcolor="rgba(0,0,0,0)"),
            yaxis=dict(title=y_key, backgroundcolor="rgba(0,0,0,0)"),
            zaxis=dict(title=z_key, backgroundcolor="rgba(0,0,0,0)"),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=420,
        showlegend=False,
    )

    return fig

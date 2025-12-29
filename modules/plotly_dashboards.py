from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import plotly.graph_objects as go


def make_vocal_signature_radar(features: Dict, title: str = "Vocal signature") -> go.Figure:
    """Radar chart summarizing a clip with normalized scalar stats.

    Uses means of selected frame-wise features and scales each axis to [0,1]
    using robust percentiles computed within the clip.
    """

    # Candidate axes (frame-wise arrays)
    axes = [
        ("spectral_entropy", "Spectral entropy"),
        ("spectral_skewness", "Spectral skewness"),
        ("spectral_flatness", "Spectral flatness"),
        ("spectral_slope", "Spectral slope"),
        ("spectral_centroid", "Spectral centroid"),
        ("spectral_spread", "Spectral spread"),
        ("spectral_crest", "Spectral crest"),
        ("onset_strength", "Onset strength"),
        ("amplitude", "Amplitude"),
    ]

    values = []
    labels = []

    for key, label in axes:
        if key not in features or not isinstance(features[key], np.ndarray):
            continue
        arr = np.asarray(features[key], dtype=np.float32)
        if arr.ndim != 1 or arr.size < 4:
            continue

        # Robust normalize within-clip for comparability.
        lo = float(np.percentile(arr, 5))
        hi = float(np.percentile(arr, 95))
        mean = float(np.mean(arr))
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
            )
        ],
        layout=go.Layout(
            title=title,
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1]),
            ),
            showlegend=False,
            margin=dict(l=20, r=20, t=40, b=20),
        ),
    )

    return fig


def make_timeseries_figure(features: Dict, keys: Iterable[str], title: str) -> go.Figure:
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
        margin=dict(l=20, r=20, t=40, b=20),
        height=260,
        legend=dict(orientation="h"),
    )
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
                    opacity=0.9,
                    showscale=True,
                    colorbar=dict(title=color_key),
                ),
            )
        ]
    )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(title=x_key),
            yaxis=dict(title=y_key),
            zaxis=dict(title=z_key),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=420,
        showlegend=False,
    )

    return fig

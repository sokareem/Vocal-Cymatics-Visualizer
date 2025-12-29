from __future__ import annotations

from typing import Dict

import numpy as np


def resample_feature_1d(values: np.ndarray, src_times: np.ndarray, dst_times: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(dst_times.shape[0], dtype=np.float32)

    values = np.asarray(values, dtype=np.float32)
    src_times = np.asarray(src_times, dtype=np.float32)
    dst_times = np.asarray(dst_times, dtype=np.float32)

    # Ensure increasing src_times for np.interp
    order = np.argsort(src_times)
    src_times = src_times[order]
    values = values[order]

    return np.interp(dst_times, src_times, values).astype(np.float32)


def resample_feature_2d(values: np.ndarray, src_times: np.ndarray, dst_times: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("values must be 2D")

    rows = []
    for r in range(values.shape[0]):
        rows.append(resample_feature_1d(values[r], src_times, dst_times))

    return np.stack(rows, axis=0)


def resample_features_to_fps(features: Dict, fps: int) -> Dict:
    """Resample frame-based features to a target visualization FPS.

    Assumes `features['time']` is in seconds and corresponds to frame-wise arrays.
    """
    if "time" not in features or "duration" not in features:
        return features

    duration = float(features["duration"])
    if duration <= 0:
        return features

    src_t = np.asarray(features["time"], dtype=np.float32)
    if src_t.size < 2:
        return features

    n = int(np.floor(duration * fps))
    n = max(n, 1)
    dst_t = (np.arange(n, dtype=np.float32) / float(fps)).astype(np.float32)

    out = dict(features)
    out["time"] = dst_t

    for key, value in list(features.items()):
        if key in {"time", "duration", "tempo", "beat_frames", "beat_times"}:
            continue

        if isinstance(value, np.ndarray):
            if value.ndim == 1 and value.shape[0] == src_t.shape[0]:
                out[key] = resample_feature_1d(value, src_t, dst_t)
            elif value.ndim == 2 and value.shape[1] == src_t.shape[0]:
                out[key] = resample_feature_2d(value, src_t, dst_t)

    out["duration"] = float(dst_t[-1]) if dst_t.size > 1 else 0.0
    return out

from __future__ import annotations

from typing import Dict

import numpy as np


def add_pca_timbre_features(features: Dict, n_components: int = 2) -> Dict:
    """Add timbre PCA components derived from MFCC frames.

    Produces:
      - timbre_pca_0
      - timbre_pca_1

    If MFCC isn't present, returns features unchanged.
    """
    mfcc = features.get("mfcc")
    if not isinstance(mfcc, np.ndarray) or mfcc.ndim != 2:
        return features

    # mfcc is (n_mfcc, n_frames)
    n_frames = int(mfcc.shape[1])
    if n_frames < 2:
        return features

    try:
        from sklearn.decomposition import PCA
    except Exception:
        return features

    x = mfcc.T.astype(np.float32, copy=False)  # (n_frames, n_mfcc)
    # Center for stability
    x = x - x.mean(axis=0, keepdims=True)

    k = int(max(1, min(n_components, x.shape[1], 2)))
    pca = PCA(n_components=k, svd_solver="auto", random_state=0)
    z = pca.fit_transform(x).astype(np.float32)

    out = dict(features)
    out["timbre_pca_0"] = z[:, 0]
    out["timbre_pca_1"] = z[:, 1] if z.shape[1] > 1 else np.zeros(n_frames, dtype=np.float32)
    return out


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


def resample_feature_1d_max_pool(values: np.ndarray, src_times: np.ndarray, dst_times: np.ndarray, fps: int) -> np.ndarray:
    """Resample by max-pooling within each destination frame window.

    This is used for amplitude to avoid missing short transients when
    converting frame-based features to 60fps.
    """
    if values.size == 0:
        return np.zeros(dst_times.shape[0], dtype=np.float32)

    values = np.asarray(values, dtype=np.float32)
    src_times = np.asarray(src_times, dtype=np.float32)
    dst_times = np.asarray(dst_times, dtype=np.float32)

    order = np.argsort(src_times)
    src_times = src_times[order]
    values = values[order]

    dt = 1.0 / float(max(fps, 1))
    out = np.zeros(dst_times.shape[0], dtype=np.float32)

    # Two-pointer scan over src_times for O(n)
    j0 = 0
    n_src = int(src_times.shape[0])
    for i, t0 in enumerate(dst_times):
        t1 = t0 + dt
        while j0 < n_src and src_times[j0] < t0:
            j0 += 1

        j = j0
        max_v = None
        while j < n_src and src_times[j] < t1:
            v = float(values[j])
            if max_v is None or v > max_v:
                max_v = v
            j += 1

        if max_v is None:
            # Fallback: interpolate if no samples fall in the window
            out[i] = float(np.interp(t0, src_times, values))
        else:
            out[i] = float(max_v)

    return out.astype(np.float32)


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
                if key == "amplitude":
                    out[key] = resample_feature_1d_max_pool(value, src_t, dst_t, fps=fps)
                else:
                    out[key] = resample_feature_1d(value, src_t, dst_t)
            elif value.ndim == 2 and value.shape[1] == src_t.shape[0]:
                out[key] = resample_feature_2d(value, src_t, dst_t)

    out["duration"] = float(dst_t[-1]) if dst_t.size > 1 else 0.0
    return out

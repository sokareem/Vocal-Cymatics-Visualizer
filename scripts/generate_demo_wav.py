from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import wavfile


def main() -> None:
    sr = 22050
    sec = 12.0
    n = int(sr * sec)
    t = np.arange(n, dtype=np.float32) / sr

    # A simple “voice-ish” demo: two sines + slow vibrato + amplitude envelope + a few onset pulses.
    vibrato = 0.02 * np.sin(2 * np.pi * 5.0 * t)
    f0 = 180.0 * (1.0 + vibrato)
    f1 = 360.0 * (1.0 + 0.5 * vibrato)
    phase0 = 2 * np.pi * np.cumsum(f0) / sr
    phase1 = 2 * np.pi * np.cumsum(f1) / sr

    carrier = 0.55 * np.sin(phase0) + 0.30 * np.sin(phase1)

    env = 0.25 + 0.75 * (0.5 * (1 - np.cos(2 * np.pi * t / sec)))  # smooth loop envelope
    pulses = np.zeros_like(t)
    for p in [1.0, 2.0, 3.5, 5.0, 7.0, 8.5, 10.0]:
        pulses += np.exp(-0.5 * ((t - p) / 0.03) ** 2)
    pulses = np.clip(pulses, 0, 1)

    y = carrier * (0.35 * env + 0.65 * pulses)

    mx = float(np.max(np.abs(y)))
    if mx > 0:
        y = y / mx

    out_dir = Path("audio_samples")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "demo_loop.wav"

    wavfile.write(out_path, sr, (y * 0.9 * np.iinfo(np.int16).max).astype(np.int16))
    print(out_path.as_posix())


if __name__ == "__main__":
    main()

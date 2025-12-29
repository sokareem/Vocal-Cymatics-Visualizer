# Feature Mappings (Draft)

Goal: translate audio into a **loopable, generative, interactive 3D model** that preserves the feel described in the reference captions: amplitude-driven particle emission and lifetime at **60 fps**, with density managed via fadeouts.

## Frame model (60 fps)
- Treat each visual update as one “frame” at 60 fps.
- For offline analysis, compute features on fixed windows aligned to $\Delta t = 1/60$ seconds.
- For realtime analysis, accumulate microphone samples into ~16.67ms chunks and update the visual once per chunk.

Each emitted particle carries:
- `amp`: normalized RMS amplitude in $[0,1]$
- `lifetime_frames`: base lifetime scaled by amplitude
- `age_frames`: increments each frame
- `alpha`: fadeout based on `age_frames / lifetime_frames`

## Core audio features
### 1) Amplitude (energy)
- Extract: RMS per frame (librosa feature / direct chunk RMS)
- Normalize: running min/max or exponential moving normalization
- Visual:
  - particle size $\propto amp$
  - emission rate $\propto amp$
  - lifetime $\propto amp$ (with a minimum lifetime to keep sparse quiet content visible)

### 2) Pitch (fundamental frequency)
- Extract: YIN / pYIN pitch track on each frame
- Normalize: map to $[0,1]$ using `fmin..fmax` from config
- Visual:
  - `x` coordinate = normalized pitch (optionally centered to [-1,1])
  - optional color hue = pitch (for tonal languages, pitch contours become “semantic color”)

### 3) Timbre / tone
- Extract: MFCC vector (e.g., 13 coeffs) per frame
- Reduce:
  - MVP: use 1–2 simple projections (MFCC[0], MFCC[1])
  - Manifold mode: stack MFCC (+ optional chroma + spectral centroid) and run UMAP -> 3D
- Visual:
  - `y` coordinate = timbre embedding component
  - clustering emerges as neighborhoods in the embedding

### 4) Rhythm / cadence
- Extract:
  - onset strength envelope per frame
  - tempo / beat estimates for longer windows
- Visual:
  - `z` coordinate = onset strength (or time-wrapped phase for looping)
  - global “pulse” driver = beat phase, modulating particle drift

## Connectivity (“dialogues”)
- Compute a similarity graph over recent frames (sliding window):
  - feature vector: MFCC + chroma + spectral centroid + pitch
  - similarity: cosine
  - connect each node to k nearest neighbors above threshold
- Visual:
  - edges as faint lines between recent particles (decay with age)

## Cymatics-inspired motion field (later phase)
- Maintain a simple wave field that displaces particles:
  - radial wave: $d = amp \cdot \sin(k r - \omega t)$
  - choose $k$ based on dominant frequency band
- Visual:
  - points ripple outward during strong vocal bursts
  - low-frequency whale calls create slow, wide “breathing” waves

## Recommended MVP mapping (offline + Streamlit)
- Features: `amp`, `pitch`, `onset_strength` + spectral shape metrics
- Point cloud:
  - `x` = pitch
  - `y` = mfcc_0
  - `z` = onset_strength or time
  - color = chroma centroid or pitch
  - alpha/lifetime = amplitude

## Requested dashboard formats (like the reference screenshot)
### 1) 3D feature-space scatter views
Examples:
- Flatness / frequency / slope space
- Spread / centroid / entropy space

### 2) “Vocal signature” radar
Summarize the clip as a polar/radar chart using normalized means of:
- spectral entropy, skewness, flatness, slope, centroid, spread, crest
- onset strength and amplitude

### 3) Time-series traces
Stacked line plots over time for:
- pitch / amplitude / onset strength
- spectral entropy / flatness / skewness / slope

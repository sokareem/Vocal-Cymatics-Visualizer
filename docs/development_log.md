# Development Log — Vocal Cymatics Visualizer

This log records decisions, environment notes, and progress in a reviewable, chronological format.

## 2025-12-29 — Step 1: Initialization & Environment Setup

### Agent + Host Capabilities
- Agent: GitHub Copilot (model: GPT-5.2)
- Host OS: Windows
- Workspace root: `c:\VocalCymaticsVisualizer`

### Tooling Decisions
- TouchDesigner: Not auto-installable from this environment. If desired, install manually from https://derivative.ca/ and we can integrate via file export (CSV/JSON point clouds) or OSC/MIDI control.
- Primary runtime: Python (virtual environment already present at `.venv`).
- UI/visualization: Prefer Streamlit + Plotly for interactive 3D in a browser (reliable on Windows without VTK).

### Python Environment
- Configured virtual environment: `.venv`
- Reported Python version: 3.14.0

### Dependency Installation Notes
Installed/verified in `.venv`:
- `numpy`, `scipy`, `librosa`, `streamlit`
- `sounddevice` (works on Windows via wheels)
- `plotly`, `matplotlib`, `networkx`, `umap-learn`

Known issues / blockers:
- `pyaudio` fails to build on Windows without PortAudio headers (`portaudio.h` missing). This is expected; use `sounddevice` for realtime microphone input.
- `pyvista` requires `vtk`; `vtk` was not available via pip for the current Python version/environment during verification. Default visualization path therefore avoids PyVista/VTK.

### Repo Hygiene
- Split dependencies into:
  - `requirements.txt` (core, Windows-friendly)
  - `requirements-optional.txt` (native/heavy/OS-specific)

### Next
Proceed to Step 2 (Research & Analysis) with a focus on feature mappings and a reproducible, non-scraping-based approach (Instagram content may require login/anti-bot barriers).

## 2025-12-29 — Step 2: Research & Analysis (initial)

### Reference mechanics validated from public reel captions
Song thrush reel (DKpXRp1NQ-h):
- “Datapoint model modulated by amplitude oscillations”
- “No fixed measurements on the axes”
- Each point has:
  - amplitude value (scale 0..1)
  - emission lifetime measured in frames at 60 fps
- Per-point fadeout timer used to avoid excessive density
- Animation is generative and meant to loop indefinitely

European starling reel (DKfIgFqtQZq):
- Same per-point amplitude (0..1) and lifetime (frames @ 60fps) model
- Notes about mimicry and possible polyphony; analyzed with an approach similar to contemporary music analysis

### Implications for our implementation
- Maintain a particle buffer where each particle has: position, color, amplitude, age_frames, lifetime_frames.
- Rendering loop targets 60 fps; each update spawns new particles from the latest audio frame and ages/fades older ones.
- Avoid fixed axes labeling; use normalized feature spaces and camera navigation to emphasize interpretive geometry.

## 2025-12-29 — Step 3/4: Architecture + MVP implementation

### Architecture delivered
- Documented in `docs/architecture.md`.
- Modular pipeline: input (file/mic) → feature extraction → resampling to target FPS → particle system → renderer/UI.

### MVP delivered (offline + minimal realtime)
- `main.py`: offline CLI builds an animated 3D point cloud and exports `output/point_cloud.html`.
- `app_streamlit.py`: interactive upload-based visualization + minimal microphone prototype.

### Key implementation choices
- Default renderer is Plotly 3D (works reliably on Windows without VTK).
- `modules/point_cloud.py` is now import-safe even if PyVista/VTK is unavailable.
- Particle randomness is deterministic via `generative.random_seed` to support loopable generative playback.

### Constraints encountered
- `pyaudio` build fails on Windows due to missing PortAudio headers (`portaudio.h`); realtime input uses `sounddevice`.
- `pyvista` requires `vtk` which may be unavailable for the current Python version; kept as optional.

## 2025-12-29 — Dashboard expansion (multi-graph UI)

### Requested formats implemented
- Multiple plots per analysis run (in addition to the animated point cloud):
  - 3D feature-space scatter (customizable X/Y/Z/color)
  - “Vocal signature” radar chart
  - Time-series traces for pitch/rhythm/amplitude and spectral shape metrics

### New spectral features added (frame-wise)
- `spectral_entropy`
- `spectral_skewness`
- `spectral_flatness`
- `spectral_slope`
- `spectral_crest`
- `spectral_spread`

## 2025-12-29 — Datapoint model parity (Lucio-style)

Implemented per-point fields to match the captioned datapoint model:
- **Color** indicates dominant frequency band at emission (`spectral_band_index`, computed from band energies)
- **Amplitude** value in [0,1]
- **Lifetime** exposed in seconds (derived from frames @ configured FPS)
- **Absolute emission time** exposed in seconds (from the feature `time` vector)

These fields are shown via hover tooltips in Plotly 3D views.

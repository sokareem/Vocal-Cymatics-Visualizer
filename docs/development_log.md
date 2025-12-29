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

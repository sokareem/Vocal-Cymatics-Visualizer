# Architecture (Step 3)

This is a modular audio→features→geometry pipeline designed to support:
- offline rendering from uploaded MP3/WAV
- realtime microphone capture
- loopable, generative particle/point-cloud visuals (60fps-style lifetimes)

## Modules

### Input
- [modules/audio_input.py](modules/audio_input.py)
  - `FileAudioLoader`: loads audio via librosa (MP3/WAV/etc)
  - `RealtimeAudioInput`: microphone capture via `sounddevice`
  - `AudioBufferManager`: rolling history buffer

### Analysis
- [modules/feature_extraction.py](modules/feature_extraction.py)
  - `AudioFeatureExtractor`: pitch (pYIN), MFCC, chroma, amplitude, spectral, onset/tempo
  - `AudioPreprocessor`: noise reduction + normalization helpers
- [modules/feature_resampling.py](modules/feature_resampling.py)
  - resamples frame-based features to a target visualization FPS (default 60)

### Visualization
- Particle system + mapping
  - [modules/point_cloud.py](modules/point_cloud.py)
    - `PointCloudGenerator`: manages a particle buffer with amplitude-driven emission + lifetime fadeouts
    - `PointCloud3DVisualizer`: optional PyVista renderer (requires VTK)
- Web-friendly 3D rendering
  - [modules/plotly_point_cloud.py](modules/plotly_point_cloud.py)
    - builds a Plotly 3D scatter animation usable in Streamlit and exported as HTML

### UI / Entry points
- [app_streamlit.py](app_streamlit.py): interactive offline upload + minimal realtime mic prototype
- [main.py](main.py): CLI offline renderer producing a self-contained HTML animation

## Data flow
1) Input waveform `y(t)`
2) Extract frame-wise features (pitch, RMS, MFCC aggregate, onset)
3) Resample features to 60fps-style frames
4) For each visual frame:
   - emit particles based on amplitude
   - assign per-particle lifetime in frames
   - apply fadeout/decay to manage density
5) Render as a loopable, navigable 3D point cloud

## Known constraints (Windows)
- `pyaudio` often fails without PortAudio headers; we use `sounddevice`.
- `pyvista` requires `vtk`; VTK wheels may not exist for newer Python versions.
  - Default path is Streamlit + Plotly.

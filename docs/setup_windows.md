# Windows Setup Notes

## Recommended install
```powershell
C:/VocalCymaticsVisualizer/.venv/Scripts/python.exe -m pip install -r requirements.txt
```

## Realtime microphone input
### Preferred (works on Windows)
Use `sounddevice`.

### PyAudio (optional / harder on Windows)
`pyaudio` frequently fails to install from source because it needs PortAudio headers (`portaudio.h`).

If you want PyAudio anyway:
- Install PortAudio development files (or use a prebuilt PyAudio wheel matching your Python version).
- Then retry:
```powershell
C:/VocalCymaticsVisualizer/.venv/Scripts/python.exe -m pip install pyaudio
```

## 3D visualization
### Recommended (no VTK)
Use Plotly 3D scatter (great inside Streamlit).

### PyVista/VTK (optional)
PyVista depends on VTK wheels that may not exist for your Python version. If you install a Python version with VTK wheels available, then:
```powershell
C:/VocalCymaticsVisualizer/.venv/Scripts/python.exe -m pip install vtk pyvista
```

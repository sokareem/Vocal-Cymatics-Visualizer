# Vocal Cymatics Visualizer

**A realtime/offline audio visualizer inspired by Lucio Arese's bioacoustic 3D models, capturing vocal elements in generative point clouds and manifolds.**

## Project Overview

This application translates vocal cadences from birds, whales, humans, and other lifeforms into dynamic 3D cymatics-inspired visualizations. Sound features—amplitude, pitch, timbre, rhythm, and cadence—are mapped to spatial geometries creating abstract, loopable structures that reveal the hidden choreography of sound.

## Inspiration

Based on analysis of Lucio Arese's "Seeing Birdsong" project (@lucioarese), which visualizes animal vocalizations through:
- **Point Cloud Dynamics**: Amplitude-modulated particles with lifetime fadeouts
- **Manifold Compression**: MFCC/chroma features reduced via UMAP into 3D "nervous systems"
- **Sonic Dialogues**: Neighborhood-preserving spaces showing attractions, divergences, and connections
- **Generative Looping**: Ever-changing shapes that interpret vocal complexities

## Features

### Audio Input
- Realtime microphone capture (e.g., live Yoruba chants, bird songs)
- MP3/WAV file upload for offline synthesis
- Multi-source handling (polyphonic separation)

### Feature Extraction
- **Pitch**: YIN algorithm for fundamental frequency contours
- **Tone/Timbre**: MFCC coefficients for timbral texture clustering
- **Rhythm**: Onset detection and tempo/BPM analysis
- **Cadence**: Temporal phrasing and repetition patterns
- **Amplitude**: Dynamic envelope tracking with scaling

### Visualization Modes
- **Point Clouds**: Particles positioned by pitch/tone/time with amplitude-driven lifetimes
- **Manifolds**: Dimensionality-reduced 3D spaces (UMAP/t-SNE) showing sonic similarities
- **Connection Graphs**: Network edges linking related sound segments
- **Cymatics Simulation**: Wave propagation through particle systems

### Interactive Features
- 3D navigation and camera controls
- Feature mapping customization
- Export to video, OBJ models, or image sequences
- Loopable generative variations

## Technology Stack

- **Audio Processing**: librosa, aubio, essentia
- **Numerical Computing**: numpy, scipy
- **3D Visualization**: pyvista, vispy, plotly
- **Realtime Input**: pyaudio, sounddevice
- **Dimensionality Reduction**: scikit-learn (UMAP), openTSNE
- **Web UI**: streamlit, gradio
- **Graph Analysis**: networkx

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install core dependencies (works cross-platform)
pip install -r requirements.txt

# Optional: platform-specific / heavyweight dependencies
pip install -r requirements-optional.txt
```

## Usage

### Realtime Visualization
```bash
python main.py --realtime --source microphone
```

### File Processing
```bash
python main.py --file audio_samples/yoruba_chant.mp3
```

### Web Interface
```bash
streamlit run app_streamlit.py
```

## Project Structure

```
VocalCymaticsVisualizer/
├── README.md
├── requirements.txt
├── config.yaml                  # Configuration settings
├── modules/
│   ├── audio_input.py           # Mic/file input handling
│   ├── feature_extraction.py   # Audio analysis pipeline
│   ├── point_cloud.py          # Point cloud generation
├── utils/
├── audio_samples/               # Example files
├── docs/
└── tests/
    
```

## Design Philosophy

### Feature → Visual Mappings

| Audio Feature | Visual Element | Implementation |
|--------------|---------------|----------------|
| Pitch (Hz) | X-axis position / Color hue | YIN algorithm → normalized 0-1 |
| Timbre (MFCC) | Y-axis clusters | MFCC 13 coeffs → UMAP to 1D |
| Amplitude (dB) | Point size / lifetime | RMS envelope → particle fade |
| Rhythm (BPM) | Z-axis motion / pulse | Onset strength → position shifts |
| Cadence | Loop structure | Tempo tracking → cycle timing |
| Spectral Centroid | Brightness | Frequency center → emission intensity |

### Manifold Construction

1. Extract 60-100ms audio frames
2. Compute multi-feature vectors (MFCC + chroma + spectral features)
3. Apply UMAP reduction: high-dim → 3D coordinates
4. Similar sounds cluster; transitions create trajectories
5. Neighborhood graph adds connection edges

### Generative Looping

- Perlin noise modulation for organic variation
- Feature-based random walks in manifold space
- Interpolation between key audio moments
- Indefinite evolution while preserving sonic character

## Cultural Considerations

For tonal languages (e.g., Yoruba) where pitch conveys semantic meaning:
- Map pitch contours to color gradients (rising = warming, falling = cooling)
- Emphasize cadence patterns as rhythmic spatial structures
- Preserve tonal relationships in manifold clustering

## Development Roadmap

- [ ] Phase 1: Core architecture and setup
- [ ] Phase 2: Audio feature extraction pipeline
- [ ] Phase 3: Basic point cloud visualization
- [ ] Phase 4: Manifold and graph visualizations
- [ ] Phase 5: Realtime processing optimization
- [ ] Phase 6: Web UI and export tools
- [ ] Phase 7: Cultural audio dataset integration
- [ ] Phase 8: VR/AR extensions

## References

- Lucio Arese: https://www.instagram.com/lucioarese/
- Song Thrush Reel: https://www.instagram.com/reel/DKpXRp1NQ-h/
- Starling Mimicry: https://www.instagram.com/reel/DKfIgFqtQZq/
- Xeno-canto Bird Sounds: https://www.xeno-canto.org/
- NOAA Whale Sounds: https://www.fisheries.noaa.gov/
- TouchDesigner: https://derivative.ca/

## License

MIT License - See LICENSE file

## Acknowledgments

Inspired by the visionary work of Lucio Arese and the intersection of bioacoustics, cymatics, and generative art.

---

**Created**: December 29, 2025  
**Version**: 1.0.0-alpha

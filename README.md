# pupil_tracker

Cross-platform (Linux / Windows) real-time pupil tracking and closed-loop experimental triggering, designed for head-fixed 2-photon (bright-pupil) and standard IR (dark-pupil) setups with Point Grey / FLIR Grasshopper USB cameras.

## Architecture

The pipeline is decoupled so GUI rendering and disk I/O never stall the real-time tracking/trigger loop:

- **`sources/`**: Pluggable `FrameSource` backends:
  - `FolderReplaySource`: replays image sequences (e.g., `2P_Photon_Movie/fullframe`) at configurable FPS for offline development and demos.
  - `OpenCVCameraSource`: any USB webcam / UVC camera.
  - `SpinnakerCameraSource`: FLIR / Point Grey USB3 cameras (Grasshopper3, Blackfly) via `pyspin`.
- **`trackers/`**: Pluggable `PupilTracker` backends:
  - `ClassicalPupilTracker`: sub-millisecond bright-pupil or dark-pupil detector with corneal glint suppression, adaptive thresholding, ellipse fitting, and confidence scoring.
- **`triggers/`**:
  - `TriggerStateMachine`: blink/bad-fit gating, causal smoothing, rolling baseline normalization, hysteresis, dwell time, and refractory period.
  - `TriggerOutput` backends: `MockTrigger`, `SerialTTLTrigger` (Arduino/Teensy/Pico over USB serial), and `NIDAQTrigger` (NI-DAQmx on Windows).
- **`gui/`**: `PyQt6` + `pyqtgraph` live viewer with interactive ROI box, fitted ellipse overlay, scrolling pupil-size trace, and live trigger controls.

## Setup (with `uv`)

```bash
uv sync --extra serial
```

For FLIR / Point Grey cameras on Windows or Linux, install the Teledyne FLIR Spinnaker SDK and add its matching Python wheel (`spinnaker_python` / `PySpin`).

## Usage

### Live GUI demo on an image folder
```bash
uv run pupil-tracker gui --folder ../2P_Photon_Movie/fullframe --fps 30 --mode bright --threshold-on 350 --threshold-off 280
```

### Headless benchmark / CSV export on an image folder
```bash
uv run pupil-tracker benchmark --folder ../2P_Photon_Movie/fullframe --mode bright --out trace.csv
```

### Run tests
```bash
uv run pytest
```

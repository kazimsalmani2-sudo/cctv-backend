# VisionPulse backend

The local API handles CCTV uploads, motion detection, analytics, reports and notifications for the [Streamlit dashboard](https://github.com/kazimsalmani2-sudo/cctv-frontend). It initializes a new local data/ directory on first run.

## Run from this repository in PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m backend.setup_models
python -m backend.api
```

Start the frontend in a second terminal. The API listens on 127.0.0.1:8765. Set VISIONPULSE_PORT in both terminals to change the port. This is a single-user setup. The API has no authentication and should stay on loopback.

## Computer vision

The setup command downloads and checks YOLO11 nano, YOLOv8 nano and YOLO11 nano pose weights in models/. Inference runs locally on sampled frames using PyTorch, with CPU fallback. Each job starts a fresh ByteTrack session. Completed runs are saved individually under data/processed/sessions/. The motion-only mode skips both networks.

Occupancy counts visible people per sample. A track ID can change across occlusions. Activity estimates use joint geometry and bounding-box movement, not a trained action classifier. Camera movement may produce false movement. Paths are in processed video pixels.

## Tests

Install pytest and run `python -m pytest -q tests/test_backend.py`. For the complete integration suite, clone cctv-frontend alongside this repository, install its requirements into the test environment and run `python -m pytest -q`. Tests use temporary storage and synthetic footage.

# VisionPulse backend

The local API handles CCTV uploads, motion detection, analytics, reports and notifications for the [Streamlit dashboard](https://github.com/kazimsalmani2-sudo/cctv-frontend). It initializes a new local data/ directory on first run.

## Run from this repository in PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m backend.api
```

Start the frontend in a second terminal. The API listens on 127.0.0.1:8765. Set VISIONPULSE_PORT in both terminals to change the port. This is a single-user setup. The API has no authentication and should stay on loopback.

## Tests

Install pytest and run `python -m pytest -q tests/test_backend.py`. For the complete integration suite, clone cctv-frontend alongside this repository, install its requirements into the test environment and run `python -m pytest -q`. Tests use temporary storage and synthetic footage.

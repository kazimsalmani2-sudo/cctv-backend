"""Optional npm entry points for the existing Python workspace."""
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
import venv

ROOT = Path(__file__).resolve().parent
UI = ROOT.parent / "cctv-frontend"
EXE = "Scripts/python.exe" if os.name == "nt" else "bin/python"


def main(action):
    env = ROOT / ".venv"
    if not (env / EXE).exists() and (ROOT.parent / ".venv" / EXE).is_file():
        env = ROOT.parent / ".venv"
    python = env / EXE
    if action == "install":
        if not python.exists():
            venv.create(env, with_pip=True)
        args = ["-r", "requirements.txt"]
        if (UI / "requirements.txt").is_file():
            args += ["-r", str(UI / "requirements.txt")]
        subprocess.run([python, "-m", "pip", "install", "--disable-pip-version-check",
                        "--quiet", *args], cwd=ROOT, check=True)
        return subprocess.call([python, "-m", "backend.setup_models"], cwd=ROOT)
    if not python.exists():
        raise SystemExit("Run npm install first.")
    if action == "backend" or not (UI / "app.py").exists():
        return subprocess.call([python, "-m", "backend.api"], cwd=ROOT)
    address = "http://127.0.0.1:8501"
    try:
        with urlopen(address + "/_stcore/health", timeout=2) as response:
            if response.read(16).strip() == b"ok":
                print("Streamlit is already running at", address)
                return 0
    except OSError:
        pass
    print("Open", address, flush=True)
    return subprocess.call([python, "-m", "streamlit", "run", "app.py",
                            "--server.address", "127.0.0.1", "--server.port", "8501"], cwd=UI)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))

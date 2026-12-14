"""Comprehensive Phase 1 & Phase 2 integration tests for VisionPulse."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import sys
import threading
PROJECT_ROOT = Path(__file__).resolve().parents[2] / "cctv-frontend"
sys.path.insert(0, str(PROJECT_ROOT))
from backend import api
from backend import config_manager
from frontend.api import notification_manager, data_manager, video_processor, video_validator, media
from frontend import navigation



def _make_sample_video_bytes(tmp_path: Path, filename: str = "sample_cctv.mp4", frames: int = 12) -> bytes:
    """Create a synthetic CCTV video with a moving bright rectangle."""
    out = tmp_path / filename
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((240, 320, 3), 24, dtype=np.uint8)
        x = 20 + i * 18
        cv2.rectangle(frame, (x, 60), (x + 55, 160), (235, 220, 180), -1)
        writer.write(frame)
    writer.release()
    return out.read_bytes()


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate all VisionPulse backend storage paths inside tmp_path."""
    data_dir = tmp_path / "data"
    monkeypatch.setattr(config_manager, "DATA_DIR", data_dir)
    monkeypatch.setattr(config_manager, "UPLOADS_DIR", data_dir / "uploads")
    monkeypatch.setattr(config_manager, "PROCESSED_DIR", data_dir / "processed")
    monkeypatch.setattr(config_manager, "EXPORTS_DIR", data_dir / "exports")
    monkeypatch.setattr(config_manager, "SETTINGS_PATH", data_dir / "settings.json")
    monkeypatch.setattr(config_manager, "APP_STATE_PATH", data_dir / "app_state.json")
    monkeypatch.setattr(config_manager, "NOTIFICATIONS_PATH", data_dir / "notifications.json")
    api.bootstrap()
    with api.HTTPServer(("127.0.0.1", 0), api.Handler) as server:
        monkeypatch.setenv("VISIONPULSE_PORT", str(server.server_port))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield data_dir
        finally:
            server.shutdown()
            thread.join()


def test_streamlit_all_11_pages_render_without_exceptions(isolated_data_dir: Path) -> None:
    """Use Streamlit AppTest to verify all 11 pages navigate and render cleanly."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    for page_name in navigation.PAGE_NAMES:
        at.sidebar.button(key=f"nav_{page_name}").click().run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
        assert at.session_state["current_page"] == page_name


def test_streamlit_all_11_pages_with_populated_telemetry(isolated_data_dir: Path, tmp_path: Path) -> None:
    """Verify all 11 pages render cleanly when populated with a processed video and notifications."""
    payload = _make_sample_video_bytes(tmp_path, "populated_cam.mp4", frames=12)
    ingested = video_validator.ingest_uploaded_video("populated_cam.mp4", payload)
    assert ingested["ok"] is True
    vid_id = ingested["video"]["video_id"]
    assert media(ingested["video"], "original") == payload
    assert media(ingested["video"], "preview").startswith(b"\xff\xd8")
    progress = []
    proc = video_processor.process_video(vid_id, progress_callback=lambda pct, *_: progress.append(pct))
    assert progress[-1] == 1.0
    assert media(ingested["video"], "processed")
    assert proc["ok"] is True

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    for page_name in navigation.PAGE_NAMES:
        at.sidebar.button(key=f"nav_{page_name}").click().run()
        assert not at.exception, f"Populated exception on page {page_name}: {at.exception}"
        assert at.session_state["current_page"] == page_name

    # Clean up generated artifacts inside tmp_path
    data_manager.delete_video(vid_id)


def test_interactive_ui_controls_across_pages(isolated_data_dir: Path, tmp_path: Path) -> None:
    """Verify key interactive buttons on Overview, Ask AI, AI Reports, Alerts, and Settings work end-to-end."""
    payload = _make_sample_video_bytes(tmp_path, "gate_cam.mp4", frames=10)
    ingested = video_validator.ingest_uploaded_video("gate_cam.mp4", payload)
    assert ingested["ok"] is True
    vid_id = ingested["video"]["video_id"]
    assert video_processor.process_video(vid_id)["ok"] is True

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Overview -> Open Monitoring button jumps to CCTV Monitoring
    at.button(key="ov_open_monitoring").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "CCTV Monitoring"

    # Ask AI -> click suggested question and clear chat
    at.sidebar.button(key="nav_Ask AI").click().run()
    at.button(key="suggest_q_0").click().run()
    assert not at.exception
    assert len(at.session_state["ask_ai_history"]) == 2
    at.button(key="ask_ai_clear_btn").click().run()
    assert at.session_state["ask_ai_history"] == []

    # AI Reports -> prepare JSON & CSV exports
    at.sidebar.button(key="nav_AI Reports").click().run()
    at.button(key="btn_prep_json").click().run()
    at.button(key="btn_prep_csv").click().run()
    assert not at.exception
    assert "export_json_ready" in at.session_state
    assert "export_csv_ready" in at.session_state

    # Alerts -> mark all read
    at.sidebar.button(key="nav_Alerts & Notifications").click().run()
    at.button(key="alerts_mark_all").click().run()
    assert not at.exception
    assert notification_manager.get_unread_count() == 0

    # Settings -> restore defaults
    at.sidebar.button(key="nav_Settings").click().run()
    at.button(key="settings_restore_defaults").click().run()
    assert not at.exception

    data_manager.delete_video(vid_id)

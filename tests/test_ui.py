"""Optional end-to-end tests with a sibling frontend checkout."""
import sys
import threading
from pathlib import Path

import pytest

from backend import api

PROJECT_ROOT = Path(__file__).resolve().parents[2] / "cctv-frontend"
if not (PROJECT_ROOT / "app.py").is_file():
    pytest.skip("Requires the sibling cctv-frontend checkout", allow_module_level=True)

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
sys.path.insert(0, str(PROJECT_ROOT))
from frontend import navigation
from frontend.api import data_manager, media, notification_manager, upload, video_processor


@pytest.fixture(autouse=True)
def running_api(isolated_data_dir, monkeypatch):
    with api.HTTPServer(("127.0.0.1", 0), api.Handler) as server:
        monkeypatch.setenv("VISIONPULSE_PORT", str(server.server_port))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()


def test_streamlit_all_11_pages_render_without_exceptions() -> None:
    """Use Streamlit AppTest to verify all 11 pages navigate and render cleanly."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    for page_name in navigation.PAGE_NAMES:
        at.sidebar.button(key=f"nav_{page_name}").click().run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
        assert at.session_state["current_page"] == page_name


def test_streamlit_all_11_pages_with_populated_telemetry(sample_video: bytes) -> None:
    """Verify all 11 pages render cleanly when populated with a processed video and notifications."""
    ingested = upload("populated_cam.mp4", sample_video)
    assert ingested["ok"] is True
    vid_id = ingested["video"]["video_id"]
    assert media(ingested["video"], "original") == sample_video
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


def test_interactive_ui_controls_across_pages(sample_video: bytes) -> None:
    """Verify key interactive buttons on Overview, Ask AI, AI Reports, Alerts, and Settings work end-to-end."""
    ingested = upload("gate_cam.mp4", sample_video)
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

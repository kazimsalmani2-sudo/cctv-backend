"""Comprehensive Phase 1 & Phase 2 integration tests for VisionPulse."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


from backend import api
from backend import (
    analytics,
    config_manager,
    data_manager,
    notification_manager,
    report_generator,
    video_processor,
    video_validator,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
    return data_dir


def test_bootstrap_initializes_data_files(isolated_data_dir: Path) -> None:
    """Ensure bootstrap creates all required CSVs, directories, and settings.json."""
    for folder in ("uploads", "processed", "exports"):
        assert (isolated_data_dir / folder).is_dir()
    for csv_name in ("videos.csv", "frame_metrics.csv", "processing_history.csv", "motion_events.csv", "activity_logs.csv"):
        assert (isolated_data_dir / csv_name).is_file()
    assert (isolated_data_dir / "settings.json").is_file()


def test_upload_validation_and_sanitization(isolated_data_dir: Path, tmp_path: Path) -> None:
    """Verify empty, unsupported, corrupted, duplicate, and valid video uploads."""
    assert ".." not in data_manager.sanitize_filename("../../evil/cam clip?.mp4")

    empty_res = video_validator.ingest_uploaded_video("empty.mp4", b"")
    assert empty_res["ok"] is False

    bad_ext = video_validator.ingest_uploaded_video("notes.txt", b"hello")
    assert bad_ext["ok"] is False

    corrupt = video_validator.ingest_uploaded_video("broken.mp4", b"not_a_real_mp4_stream")
    assert corrupt["ok"] is False

    payload = _make_sample_video_bytes(tmp_path, "lobby_cam.mp4")
    ok_res = video_validator.ingest_uploaded_video("lobby_cam.mp4", payload)
    assert ok_res["ok"] is True
    assert ok_res["is_duplicate"] is False
    assert ok_res["video"]["resolution"] == "320x240"

    dup_res = video_validator.ingest_uploaded_video("lobby_cam_copy.mp4", payload)
    assert dup_res["ok"] is True
    assert dup_res["is_duplicate"] is True
    assert len(data_manager.list_videos()) == 1


def test_opencv_processing_analytics_reports_and_cleanup(isolated_data_dir: Path, tmp_path: Path) -> None:
    """Verify full OpenCV video processing, Pandas analytics, reports, notifications, settings, and deletion."""
    payload = _make_sample_video_bytes(tmp_path, "hallway.mp4", frames=15)
    ingested = video_validator.ingest_uploaded_video("hallway.mp4", payload)
    assert ingested["ok"] is True
    vid_id = ingested["video"]["video_id"]

    progress_updates: list[float] = []
    res = video_processor.process_video(
        vid_id,
        progress_callback=lambda pct, cur, tot, msg: progress_updates.append(pct),
    )
    assert res["ok"] is True
    assert progress_updates and progress_updates[-1] == 1.0

    summary = res["summary"]
    out_path = Path(summary["processed_path"])
    assert out_path.is_file()
    assert out_path.stat().st_size > 0
    assert summary["frames_total"] == 15

    # Verify OpenCV can read back the generated processed file
    cap = cv2.VideoCapture(str(out_path))
    assert cap.isOpened()
    ok_read, frame = cap.read()
    cap.release()
    assert ok_read and frame is not None

    # Reprocessing must not duplicate video rows
    res2 = video_processor.process_video(vid_id)
    assert res2["ok"] is True
    assert len(data_manager.list_videos()) == 1

    # Verify Pandas analytics
    kpis = analytics.get_overview_kpis()
    assert kpis["total_videos"] == 1
    assert kpis["processed_videos"] == 1
    assert kpis["total_frames_analyzed"] > 0
    assert not analytics.get_motion_over_time(vid_id).empty
    assert not analytics.get_brightness_analysis(vid_id).empty
    assert not analytics.get_processing_statistics().empty
    assert not analytics.get_video_duration_comparison().empty
    assert not analytics.get_activity_timeline().empty

    # Verify rule-based report & JSON/CSV export
    report = report_generator.build_rule_based_report(vid_id)
    assert "Rule-Based" in report["report_type"]
    json_path, json_txt = report_generator.export_report_json(report)
    csv_path, csv_txt = report_generator.export_report_csv(report)
    assert json_path.is_file() and "Rule-Based" in json_txt
    assert csv_path.is_file() and "hallway.mp4" in csv_txt

    # Verify rule-based Q&A
    ans = report_generator.answer_rule_based_question("What is the resolution and FPS?", vid_id)
    assert "320x240" in ans

    # Verify notifications
    notifs = notification_manager.get_notifications()
    assert len(notifs) >= 3
    notification_manager.mark_all_as_read()
    assert notification_manager.get_unread_count() == 0

    # Verify settings persistence
    saved_cfg = config_manager.save_settings({"frame_sampling_rate": 4, "motion_sensitivity": 40})
    assert saved_cfg["frame_sampling_rate"] == 4
    assert config_manager.load_settings()["motion_sensitivity"] == 40

    # Verify deletion
    deleted = data_manager.delete_video(vid_id)
    assert deleted is not None
    assert len(data_manager.list_videos()) == 0

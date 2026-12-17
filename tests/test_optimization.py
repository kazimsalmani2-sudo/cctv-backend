"""Tests for low-resource video processing optimizations (10 FPS, 854px max width, optional pose, ETA)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend import config_manager
from backend.ai import options
from backend.processing import jobs, motion_detector, video_processor, video_validator
from backend.setup_models import MODELS


def test_low_resource_defaults() -> None:
    cfg = config_manager.DEFAULT_SETTINGS
    assert cfg["processing_fps"] == 10
    assert cfg["max_frame_width"] == 854
    assert cfg["processing_resolution"] == "854px Max Width"

    vision_cfg = options.validate()
    assert vision_cfg["detector"] == "yolo11n.pt"
    assert vision_cfg["pose"] is False


def test_resize_preserves_aspect_ratio_and_caps_width_854() -> None:
    fhd = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out = motion_detector.resize_frame_for_processing(fhd, "854px Max Width", max_width=854)
    assert out.shape[1] == 854
    assert out.shape[0] == 480  # 1920:1080 -> 854:480

    # Even if settings say 720p, max_width=854 enforces the 854px width ceiling.
    hd = np.zeros((720, 1280, 3), dtype=np.uint8)
    out_hd = motion_detector.resize_frame_for_processing(hd, "720p (1280x720)", max_width=854)
    assert out_hd.shape[1] == 854
    assert out_hd.shape[0] == 480

    small = np.zeros((480, 640, 3), dtype=np.uint8)
    out_small = motion_detector.resize_frame_for_processing(small, "854px Max Width", max_width=854)
    assert out_small.shape[:2] == (480, 640)


def test_fps_downsampling_resizing_and_original_preserved(isolated_data_dir: Path, tmp_path: Path) -> None:
    # Build a 30 FPS, 30-frame 1280x720 clip (1.0s duration).
    clip_path = tmp_path / "hd_30fps.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    assert writer.isOpened()
    for i in range(30):
        frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
        cv2.rectangle(frame, (80 + i * 25, 160), (220 + i * 25, 420), (235, 220, 180), -1)
        writer.write(frame)
    writer.release()

    raw_bytes = clip_path.read_bytes()
    ingested = video_validator.ingest_uploaded_video("hd_30fps.mp4", raw_bytes)
    assert ingested["ok"] is True
    video = ingested["video"]
    vid_id = video["video_id"]

    progress_events: list[tuple[float, int, int, str]] = []
    res = video_processor.process_video(
        vid_id,
        vision=False,
        progress_callback=lambda pct, cur, tot, msg: progress_events.append((pct, cur, tot, msg)),
    )
    assert res["ok"] is True, res["message"]
    summary = res["summary"]

    # 30 FPS -> 10 FPS keeps ~10 frames instead of 30, and scales 1280x720 -> 854x480.
    assert summary["source_frames_total"] == 30
    assert summary["frames_total"] == 10
    assert summary["processing_fps_target"] == 10.0
    assert summary["resolution"] == [854, 480]
    assert progress_events and progress_events[-1][0] == 1.0

    # Original upload remains untouched on disk.
    assert Path(video["file_path"]).read_bytes() == raw_bytes


def test_job_checkpoint_computes_progress_and_eta() -> None:
    job = jobs.Job("vid_1234567890", False, "owner1")
    job.started -= 2.0  # simulate 2s elapsed
    job.checkpoint(20, 100, 10.0)
    assert 0.19 <= job.status["progress"] <= 0.21
    assert job.status["elapsed_seconds"] >= 2.0
    assert job.status["eta_seconds"] is not None
    assert 7.5 <= job.status["eta_seconds"] <= 9.0


@pytest.mark.skipif(not (MODELS / "yolo11n.pt").exists(), reason="Run backend.setup_models first")
def test_yolo11n_tracking_without_pose_on_30fps_clip(isolated_data_dir: Path, tmp_path: Path) -> None:
    from ultralytics.utils import ASSETS

    bus = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (960, 720))
    clip_path = tmp_path / "people_30fps.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (960, 720))
    for offset in range(18):
        shift = np.float32([[1, 0, offset * 4], [0, 1, 0]])
        writer.write(cv2.warpAffine(bus, shift, (960, 720)))
    writer.release()

    vid_id = video_validator.ingest_uploaded_video("people_30fps.mp4", clip_path.read_bytes())["video"]["video_id"]
    config_manager.save_settings({"frame_sampling_rate": 1})
    res = video_processor.process_video(vid_id, vision=True)
    assert res["ok"] is True, res["message"]
    summary = res["summary"]
    assert summary["source_frames_total"] == 18
    assert summary["frames_total"] == 6  # 18 frames @ 30 FPS -> 6 frames @ 10 FPS
    assert summary["resolution"][0] == 854
    ai = summary["vision"]
    assert ai["detector"] == "yolo11n.pt"
    assert ai["pose"] is None
    assert any(t["label"] == "person" and len(t["path"]) >= 2 for t in ai["tracks"])

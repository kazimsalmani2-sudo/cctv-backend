"""OpenCV video processing pipeline with browser-playable output and telemetry persistence."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from backend import (
    config_manager,
    data_manager,
    motion_detector,
    notification_manager,
    video_validator,
)

ProgressCallback = Callable[[float, int, int, str], None]

CODEC_CANDIDATES: list[tuple[str, str, str]] = [
    ("VP80", ".webm", "VP8 WebM (Browser-native HTML5 playback)"),
    ("avc1", ".mp4", "H.264 MP4 (Requires OpenH264/FFmpeg system library)"),
    ("mp4v", ".mp4", "MPEG-4 MP4 fallback (Downloadable; browser playback may require transcoding)"),
    ("MJPG", ".avi", "Motion JPEG AVI fallback (OpenCV compatible; download to view externally)"),
]


def format_timestamp(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS.ms."""
    total_ms = max(0, int(round(seconds * 1000)))
    hrs = total_ms // 3_600_000
    mins = (total_ms % 3_600_000) // 60_000
    secs = (total_ms % 60_000) // 1000
    ms = (total_ms % 1000) // 10
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:02d}"


def _open_browser_writer(
    video_id: str,
    fps: float,
    frame_size: tuple[int, int],
) -> tuple[cv2.VideoWriter, Path, str, str]:
    """Open a VideoWriter using the best available browser-playable codec."""
    config_manager.ensure_directories()
    for fourcc_str, ext, note in CODEC_CANDIDATES:
        out_path = config_manager.PROCESSED_DIR / f"{video_id}_processed{ext}"
        if out_path.is_file():
            try:
                out_path.unlink()
            except OSError:
                pass
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, frame_size)
        if writer.isOpened():
            return writer, out_path, fourcc_str, note
        writer.release()

    raise RuntimeError(
        "No compatible OpenCV VideoWriter codec could be initialized. "
        "Ensure FFmpeg/OpenH264 or VP8 codecs are available in the Python OpenCV build."
    )


def process_video(
    video_id: str,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run OpenCV motion analysis on an uploaded video and save processed video + telemetry."""
    video = data_manager.get_video(video_id)
    if video is None:
        raise ValueError(f"Video record '{video_id}' not found.")

    source_path = Path(str(video.get("file_path", "")))
    validation = video_validator.validate_video_file(source_path)
    if not validation.is_valid:
        notification_manager.add_notification(
            category="Processing Failed",
            title="Processing Aborted",
            message=f"Cannot process '{video.get('original_filename', video_id)}': {validation.message}",
            level="error",
            video_id=video_id,
        )
        data_manager.log_activity(
            event_type="Processing Error",
            video_id=video_id,
            filename=str(video.get("original_filename", "")),
            message=f"Validation failed before processing: {validation.message}",
        )
        return {"ok": False, "message": validation.message}

    settings = config_manager.load_settings()
    sample_rate = max(1, int(settings.get("frame_sampling_rate", 2)))
    sensitivity = int(settings.get("motion_sensitivity", 25))
    min_area = int(settings.get("min_contour_area", 500))
    high_threshold = float(settings.get("high_motion_threshold", 12.0))
    algorithm = str(settings.get("motion_algorithm", "Frame Differencing"))
    target_res_label = str(settings.get("processing_resolution", "720p (1280x720)"))

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    started_at = config_manager.utc_now_iso()
    t0 = time.perf_counter()

    data_manager.update_video_record(video_id, {"status": "Processing"})
    data_manager.log_activity(
        event_type="Processing Started",
        video_id=video_id,
        filename=str(video.get("original_filename", "")),
        message=(
            f"Started OpenCV analysis on '{video.get('original_filename', video_id)}' "
            f"(sample every {sample_rate} frame(s), {target_res_label})."
        ),
        details=f"RunID={run_id} | Algorithm={algorithm} | Sensitivity={sensitivity}",
    )
    notification_manager.add_notification(
        category="Processing Started",
        title="Processing Started",
        message=f"Analyzing '{video.get('original_filename', video_id)}' with OpenCV...",
        level="info",
        video_id=video_id,
    )

    cap: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    out_path: Path | None = None
    output_codec = ""
    codec_note = ""

    metrics_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    high_motion_notified = False
    last_motion_event_sec = -10.0

    try:
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise RuntimeError("Failed to open video stream during processing.")

        fps = float(validation.metadata.get("fps", 25.0)) or 25.0
        total_frames = max(1, int(validation.metadata.get("frame_count", 1)))

        detector = motion_detector.MotionDetector(
            sensitivity=sensitivity,
            min_contour_area=min_area,
            high_motion_threshold=high_threshold,
            algorithm=algorithm,
        )

        frame_idx = 0
        sampled_count = 0
        last_annotated: np.ndarray | None = None
        last_progress_emit = 0.0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            resized = motion_detector.resize_frame_for_processing(frame, target_res_label)
            if writer is None:
                out_h, out_w = resized.shape[:2]
                writer, out_path, output_codec, codec_note = _open_browser_writer(
                    video_id=video_id,
                    fps=fps,
                    frame_size=(out_w, out_h),
                )

            if frame_idx % sample_rate == 0 or last_annotated is None:
                timestamp_sec = round(frame_idx / fps, 3)
                timestamp_str = format_timestamp(timestamp_sec)
                result = detector.analyze_frame(
                    frame=resized,
                    timestamp_str=timestamp_str,
                    frame_index=frame_idx,
                )
                last_annotated = result.annotated_frame
                sampled_count += 1

                metrics_rows.append(
                    {
                        "metric_id": f"m_{run_id}_{frame_idx}",
                        "video_id": video_id,
                        "frame_index": frame_idx,
                        "timestamp_sec": timestamp_sec,
                        "timestamp_str": timestamp_str,
                        "motion_percent": result.motion_percent,
                        "motion_pixels": result.motion_pixels,
                        "contour_count": result.contour_count,
                        "avg_brightness": result.avg_brightness,
                        "min_brightness": result.min_brightness,
                        "max_brightness": result.max_brightness,
                        "motion_level": result.motion_level,
                    }
                )

                if (
                    result.contour_count > 0
                    and result.motion_level in ("Moderate", "High", "Critical")
                    and (timestamp_sec - last_motion_event_sec >= 0.8)
                ):
                    last_motion_event_sec = timestamp_sec
                    bbox_summary = "; ".join(f"{x},{y},{w}x{h}" for x, y, w, h in result.bboxes[:4])
                    event_rows.append(
                        {
                            "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                            "video_id": video_id,
                            "filename": str(video.get("original_filename", "")),
                            "timestamp_sec": timestamp_sec,
                            "timestamp_str": timestamp_str,
                            "frame_index": frame_idx,
                            "motion_percent": result.motion_percent,
                            "contour_count": result.contour_count,
                            "bbox_summary": bbox_summary,
                            "severity": result.motion_level,
                            "created_at": config_manager.utc_now_iso(),
                        }
                    )

                if result.motion_level in ("High", "Critical") and not high_motion_notified:
                    high_motion_notified = True
                    notification_manager.add_notification(
                        category="High Motion Level",
                        title="High Motion Level Detected",
                        message=(
                            f"Peak activity ({result.motion_percent:.1f}%) detected at {timestamp_str} "
                            f"in '{video.get('original_filename', video_id)}'."
                        ),
                        level="warning",
                        video_id=video_id,
                    )

            writer.write(last_annotated)
            frame_idx += 1

            now = time.perf_counter()
            if progress_callback is not None and (now - last_progress_emit >= 0.1 or frame_idx >= total_frames):
                last_progress_emit = now
                pct = min(0.99, frame_idx / float(max(total_frames, frame_idx)))
                progress_callback(
                    pct,
                    frame_idx,
                    max(total_frames, frame_idx),
                    f"Processing frame {frame_idx}/{max(total_frames, frame_idx)} ({sampled_count} analyzed)...",
                )

        if frame_idx == 0 or out_path is None:
            raise RuntimeError("No frames were processed from the uploaded video.")

        elapsed_sec = round(time.perf_counter() - t0, 2)
        completed_at = config_manager.utc_now_iso()

        motion_vals = [r["motion_percent"] for r in metrics_rows] or [0.0]
        bright_vals = [r["avg_brightness"] for r in metrics_rows] or [0.0]
        avg_motion = round(float(np.mean(motion_vals)), 2)
        max_motion = round(float(np.max(motion_vals)), 2)
        avg_brightness = round(float(np.mean(bright_vals)), 2)

        if writer is not None:
            writer.release()
            writer = None

        data_manager.replace_video_frame_metrics(video_id, metrics_rows)
        data_manager.replace_video_motion_events(video_id, event_rows)

        data_manager.update_video_record(
            video_id,
            {
                "processed_path": str(out_path),
                "status": "Processed",
                "processed_at": completed_at,
                "motion_event_count": len(event_rows),
                "avg_motion_percent": avg_motion,
                "max_motion_percent": max_motion,
                "avg_brightness": avg_brightness,
            },
        )

        history_record = {
            "run_id": run_id,
            "video_id": video_id,
            "filename": str(video.get("original_filename", "")),
            "status": "Completed",
            "started_at": started_at,
            "completed_at": completed_at,
            "processing_duration_sec": elapsed_sec,
            "frames_total": frame_idx,
            "frames_sampled": sampled_count,
            "sample_rate": sample_rate,
            "target_resolution": target_res_label,
            "output_codec": output_codec,
            "processed_path": str(out_path),
            "avg_motion_percent": avg_motion,
            "max_motion_percent": max_motion,
            "motion_events_detected": len(event_rows),
            "error_message": "",
        }
        data_manager.append_processing_history(history_record)

        summary_payload = {
            "run_id": run_id,
            "video_id": video_id,
            "filename": str(video.get("original_filename", "")),
            "status": "Completed",
            "processed_at": completed_at,
            "processing_duration_sec": elapsed_sec,
            "frames_total": frame_idx,
            "frames_sampled": sampled_count,
            "sample_rate": sample_rate,
            "output_codec": output_codec,
            "codec_note": codec_note,
            "processed_path": str(out_path),
            "avg_motion_percent": avg_motion,
            "max_motion_percent": max_motion,
            "avg_brightness": avg_brightness,
            "motion_events_detected": len(event_rows),
            "ai_status": "Pending Phase 3 Integration (OpenCV Motion Engine Active)",
        }
        data_manager.save_processing_summary_json(video_id, summary_payload)
        config_manager.save_app_state({"selected_video_id": video_id, "last_processed_video_id": video_id})

        if event_rows:
            data_manager.log_activity(
                event_type="Motion Event Detected",
                video_id=video_id,
                filename=str(video.get("original_filename", "")),
                message=f"Detected {len(event_rows)} motion event(s); peak {max_motion:.1f}%.",
                details=f"Average motion={avg_motion:.1f}% | Avg brightness={avg_brightness:.1f}",
            )

        data_manager.log_activity(
            event_type="Processing Completed",
            video_id=video_id,
            filename=str(video.get("original_filename", "")),
            message=(
                f"Completed processing '{video.get('original_filename', video_id)}' "
                f"in {elapsed_sec:.2f}s ({output_codec})."
            ),
            details=f"Frames={frame_idx} | Sampled={sampled_count} | Events={len(event_rows)}",
        )

        notification_manager.add_notification(
            category="Processing Completed",
            title="Video Processing Complete",
            message=(
                f"'{video.get('original_filename', video_id)}' processed in {elapsed_sec:.2f}s. "
                f"{len(event_rows)} motion event(s) logged."
            ),
            level="success",
            video_id=video_id,
        )

        if progress_callback is not None:
            progress_callback(1.0, frame_idx, frame_idx, "Processing complete.")

        return {
            "ok": True,
            "summary": summary_payload,
            "message": f"Processed {frame_idx} frames in {elapsed_sec:.2f}s.",
        }

    except Exception as exc:
        elapsed_sec = round(time.perf_counter() - t0, 2)
        completed_at = config_manager.utc_now_iso()
        data_manager.update_video_record(video_id, {"status": "Failed"})
        data_manager.append_processing_history(
            {
                "run_id": run_id,
                "video_id": video_id,
                "filename": str(video.get("original_filename", "")),
                "status": "Failed",
                "started_at": started_at,
                "completed_at": completed_at,
                "processing_duration_sec": elapsed_sec,
                "frames_total": 0,
                "frames_sampled": 0,
                "sample_rate": sample_rate,
                "target_resolution": target_res_label,
                "output_codec": output_codec,
                "processed_path": "",
                "avg_motion_percent": 0.0,
                "max_motion_percent": 0.0,
                "motion_events_detected": 0,
                "error_message": str(exc),
            }
        )
        data_manager.log_activity(
            event_type="Processing Error",
            video_id=video_id,
            filename=str(video.get("original_filename", "")),
            message=f"Processing failed for '{video.get('original_filename', video_id)}'.",
            details=str(exc),
        )
        notification_manager.add_notification(
            category="Processing Failed",
            title="Video Processing Failed",
            message=f"{video.get('original_filename', video_id)}: {exc}",
            level="error",
            video_id=video_id,
        )
        return {"ok": False, "message": str(exc)}
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()

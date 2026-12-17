"""Live USB camera processing session wired into the existing Vision (YOLO + ByteTrack) pipeline."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

import cv2

from backend import config_manager
from backend.vision import Vision
from vision.usb_camera import OBS_RECOVERY_STEPS, USBCameraError, USBCameraManager

logger = logging.getLogger(__name__)


def _build_live_vision_settings(include_pose: bool = False) -> dict[str, Any]:
    """Derive live person-detection settings from persisted settings without touching reports."""
    saved = dict(config_manager.load_settings().get("vision") or {})
    saved.update(
        {
            "classes": ["person"],
            "tracking": True,
            "boxes": True,
            "labels": True,
            "scores": True,
            "track_ids": True,
            "pose": bool(include_pose),
            "crossings": False,
            "evidence": False,
        }
    )
    return saved


class LiveCameraSession:
    """Manages one active live USB camera stream and its shared Vision pipeline."""

    def __init__(
        self,
        camera_manager: USBCameraManager | None = None,
        vision_factory: Callable[[Any, dict[str, Any]], Vision] | None = None,
    ) -> None:
        self.camera = camera_manager or USBCameraManager()
        self._vision_factory = vision_factory or (lambda folder, cfg: Vision(folder, cfg))

        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._engine: Vision | None = None

        self._running = False
        self._include_pose = False
        self._original_jpeg: bytes | None = None
        self._processed_jpeg: bytes | None = None
        self._seq = 0

        self._frames_processed = 0
        self._processing_fps = 0.0
        self._detection_count = 0
        self._tracked_count = 0
        self._track_ids: list[int] = []
        self._tracking_status = "Standby"
        self._error = ""
        self._recovery = ""

    def list_cameras(self) -> dict[str, Any]:
        """Return detected cameras and explicit OBS Virtual Camera availability."""
        cameras = self.camera.list_cameras()
        obs = next((cam for cam in cameras if cam["is_obs_virtual"]), None)
        return {
            "cameras": cameras,
            "obs_detected": obs is not None,
            "obs_index": obs["index"] if obs else None,
            "obs_guidance": OBS_RECOVERY_STEPS if obs is None else (
                f"OBS Virtual Camera detected at index {obs['index']}. "
                "Ensure scrcpy is running and 'Start Virtual Camera' is active in OBS Studio."
            ),
        }

    def connect(
        self,
        camera_index: int | None = None,
        *,
        width: int = 1280,
        height: int = 720,
        fps: int = 15,
        backend: str = "DSHOW",
        include_pose: bool = False,
    ) -> dict[str, Any]:
        """Connect to the selected non-integrated camera and start real YOLO + ByteTrack inference."""
        with self._lock:
            if self._running or self.camera.is_connected():
                return {
                    "ok": False,
                    "error": "A live camera session is already active. Disconnect before reconnecting.",
                    "recovery": "Click 'Disconnect Camera' and try again.",
                    "status": self.status(),
                }

            self._error = ""
            self._recovery = ""

            try:
                self.camera.connect_camera(
                    camera_index,
                    width=width,
                    height=height,
                    fps=fps,
                    backend=backend,
                )
            except USBCameraError as exc:
                self._error = exc.message
                self._recovery = exc.recovery
                self._tracking_status = "Connection Failed"
                return {
                    "ok": False,
                    "error": exc.message,
                    "recovery": exc.recovery,
                    "status": self.status(),
                }

            try:
                live_cfg = _build_live_vision_settings(include_pose=include_pose)
                self._engine = self._vision_factory(None, live_cfg)
            except Exception as exc:
                logger.error("Failed to initialize live Vision pipeline: %s", exc)
                self.camera.disconnect_camera()
                self._engine = None
                self._error = f"YOLO initialization failed: {exc}"
                self._recovery = (
                    "Ensure YOLO weights are installed (python -m backend.setup_models) "
                    "and check Settings -> Computer vision device configuration."
                )
                self._tracking_status = "YOLO Error"
                return {
                    "ok": False,
                    "error": self._error,
                    "recovery": self._recovery,
                    "status": self.status(),
                }

            self._include_pose = bool(include_pose)
            self._running = True
            self._frames_processed = 0
            self._processing_fps = 0.0
            self._detection_count = 0
            self._tracked_count = 0
            self._track_ids = []
            self._tracking_status = "Starting"
            self._original_jpeg = None
            self._processed_jpeg = None
            self._seq = 0
            self._stop_event.clear()

            # Process the verified initial frame immediately so previews appear at once.
            ok, first_frame, _ = self.camera.read_frame(timeout=0.5, wait_for_new=False)
            if ok and first_frame is not None:
                self._process_single_frame(first_frame, 0.0, 0)

            self._worker = threading.Thread(
                target=self._process_loop,
                name="visionpulse-live-yolo",
                daemon=True,
            )
            self._worker.start()
            return {"ok": True, "status": self.status()}

    def _process_single_frame(self, frame: Any, timestamp: float, frame_idx: int) -> None:
        engine = self._engine
        if engine is None:
            return
        canvas = frame.copy()
        rows = engine.analyze(frame, canvas, timestamp, frame_idx) or []
        people = [r for r in rows if r.get("class_id") == 0 or r.get("label") == "person"]
        track_ids = [int(r["id"]) for r in people if r.get("id") is not None]

        ok_orig, buf_orig = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        ok_proc, buf_proc = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok_orig or not ok_proc:
            raise RuntimeError("Failed to encode live JPEG frame.")

        with self._lock:
            self._original_jpeg = bytes(buf_orig)
            self._processed_jpeg = bytes(buf_proc)
            self._seq += 1
            self._frames_processed += 1
            self._detection_count = len(people)
            self._tracked_count = len(track_ids)
            self._track_ids = track_ids
            if track_ids:
                self._tracking_status = "Tracking Active (ByteTrack)"
            elif people:
                self._tracking_status = "Detecting (Awaiting Track Confirmation)"
            else:
                self._tracking_status = "Monitoring (0 People)"
            self._frame_cond.notify_all()

    def _process_loop(self) -> None:
        started_at = time.monotonic()
        fps_window_start = started_at
        fps_frames = 0

        try:
            while not self._stop_event.is_set():
                ok, frame, meta = self.camera.read_frame(timeout=0.6, wait_for_new=True)
                if self._stop_event.is_set():
                    break

                if not ok or frame is None:
                    if not self.camera.is_connected():
                        with self._lock:
                            self._error = str(meta.get("error") or "Camera disconnected.")
                            self._recovery = str(meta.get("recovery") or OBS_RECOVERY_STEPS)
                            self._tracking_status = "Disconnected"
                        break
                    continue

                now = time.monotonic()
                timestamp = round(now - started_at, 3)
                try:
                    self._process_single_frame(frame, timestamp, self._frames_processed)
                except Exception as exc:
                    logger.error("Live YOLO processing failed: %s", exc)
                    with self._lock:
                        self._error = f"YOLO processing failure: {exc}"
                        self._recovery = (
                            "Check model weights (python -m backend.setup_models) and device settings in Settings."
                        )
                        self._tracking_status = "YOLO Error"
                    break

                fps_frames += 1
                elapsed = time.monotonic() - fps_window_start
                if elapsed >= 1.0:
                    with self._lock:
                        self._processing_fps = round(fps_frames / elapsed, 1)
                    fps_window_start = time.monotonic()
                    fps_frames = 0
        finally:
            with self._lock:
                self._running = False
                engine = self._engine
                self._engine = None
                self._frame_cond.notify_all()
            if self.camera.is_connected():
                self.camera.disconnect_camera()
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass

    def disconnect(self) -> dict[str, Any]:
        """Stop live processing, release the USB camera, and close the Vision session."""
        with self._lock:
            self._stop_event.set()
            worker = self._worker
            self._running = False
            self._worker = None
            self._frame_cond.notify_all()

        self.camera.disconnect_camera()

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=3.0)

        with self._lock:
            engine = self._engine
            self._engine = None
            self._original_jpeg = None
            self._processed_jpeg = None
            self._processing_fps = 0.0
            self._detection_count = 0
            self._tracked_count = 0
            self._track_ids = []
            if not self._error:
                self._tracking_status = "Disconnected"
            self._frame_cond.notify_all()

        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass

        return {"ok": True, "status": self.status()}

    def wait_next_jpeg(self, kind: str, last_seq: int, timeout: float = 0.5) -> tuple[int, bytes | None, bool]:
        """Wait for a newer JPEG frame of kind ('original' or 'processed')."""
        with self._lock:
            if self._running and self._seq <= last_seq:
                self._frame_cond.wait(timeout=max(0.05, timeout))
            payload = self._processed_jpeg if kind == "processed" else self._original_jpeg
            return self._seq, payload, self._running

    def latest_jpeg(self, kind: str) -> bytes | None:
        """Return the latest encoded JPEG frame for snapshot checks."""
        with self._lock:
            return self._processed_jpeg if kind == "processed" else self._original_jpeg

    def status(self) -> dict[str, Any]:
        """Return thread-safe live camera & YOLO/ByteTrack telemetry."""
        cam_status = self.camera.get_status()
        with self._lock:
            engine = self._engine
            inference_ms = engine.models.info.get("inference_ms", 0.0) if engine else 0.0
            detector = engine.cfg.get("detector", "yolo11n.pt") if engine else "yolo11n.pt"
            device = engine.models.info.get("device", "cpu") if engine else "cpu"
            connected = bool(self._running and cam_status["connected"])
            return {
                "connected": connected,
                "camera_index": cam_status["camera_index"],
                "camera_name": cam_status["camera_name"],
                "backend": cam_status["backend"],
                "resolution": cam_status["resolution"],
                "target_fps": cam_status["target_fps"],
                "capture_fps": cam_status["capture_fps"],
                "processing_fps": self._processing_fps,
                "inference_ms": inference_ms,
                "detector": detector,
                "device": device,
                "include_pose": self._include_pose,
                "frames_processed": self._frames_processed,
                "detection_count": self._detection_count,
                "tracked_count": self._tracked_count,
                "track_ids": list(self._track_ids),
                "tracking_status": self._tracking_status if connected else (
                    "Error" if self._error else "Standby"
                ),
                "frame_seq": self._seq,
                "error": self._error or cam_status.get("error", ""),
                "recovery": self._recovery or cam_status.get("recovery", ""),
            }


_SESSION = LiveCameraSession()


def list_cameras() -> dict[str, Any]:
    return _SESSION.list_cameras()


def connect(
    camera_index: int | None = None,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 15,
    backend: str = "DSHOW",
    include_pose: bool = False,
) -> dict[str, Any]:
    return _SESSION.connect(
        camera_index,
        width=width,
        height=height,
        fps=fps,
        backend=backend,
        include_pose=include_pose,
    )


def disconnect() -> dict[str, Any]:
    return _SESSION.disconnect()


def status() -> dict[str, Any]:
    return _SESSION.status()


def latest_jpeg(kind: str) -> bytes | None:
    return _SESSION.latest_jpeg(kind)


def wait_next_jpeg(kind: str, last_seq: int, timeout: float = 0.5) -> tuple[int, bytes | None, bool]:
    return _SESSION.wait_next_jpeg(kind, last_seq, timeout=timeout)

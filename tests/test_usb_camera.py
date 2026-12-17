"""Unit and integration tests for the USB Mobile Camera (OBS Virtual Camera) pipeline."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import requests

from backend import api
from backend.processing.live_camera import LiveCameraSession
from backend.setup_models import MODELS
from vision.usb_camera import USBCameraConfig, USBCameraError, USBCameraManager


class _FakeCapture:
    """In-memory VideoCapture double yielding real numpy BGR frames."""

    def __init__(self, frames, *, opened: bool = True) -> None:
        self._frames = list(frames)
        self._opened = opened
        self.released = False
        self.props: dict[int, float] = {}
        self._idx = 0

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def read(self):
        if not self.isOpened():
            return False, None
        if self._idx < len(self._frames):
            frame = self._frames[self._idx]
            self._idx += 1
        elif self._frames:
            frame = self._frames[-1]
        else:
            return False, None
        if frame is None:
            return False, None
        return True, frame.copy()

    def release(self) -> None:
        self.released = True


def _sample_devices():
    return [
        (0, "TranScreen Camera"),
        (1, "Integrated Camera"),
        (2, "OBS Virtual Camera"),
    ]


def test_list_cameras_identifies_obs_and_blocks_integrated() -> None:
    mgr = USBCameraManager(device_enumerator=_sample_devices)
    devices = mgr.list_cameras()
    assert len(devices) == 3
    assert devices[1]["name"] == "Integrated Camera"
    assert devices[1]["is_integrated"] is True
    assert devices[1]["selectable"] is False
    assert devices[2]["name"] == "OBS Virtual Camera"
    assert devices[2]["is_obs_virtual"] is True
    assert devices[2]["selectable"] is True


def test_refuses_integrated_webcam_even_when_requested() -> None:
    opened_indices: list[int] = []

    def factory(idx: int, _api: int):
        opened_indices.append(idx)
        return _FakeCapture([np.zeros((480, 640, 3), dtype=np.uint8)])

    mgr = USBCameraManager(device_enumerator=_sample_devices, capture_factory=factory)
    with pytest.raises(USBCameraError) as exc_info:
        mgr.connect_camera(1)
    assert exc_info.value.code == "integrated_blocked"
    assert opened_indices == []


def test_obs_unavailable_never_falls_back_to_webcam() -> None:
    opened_indices: list[int] = []

    def factory(idx: int, _api: int):
        opened_indices.append(idx)
        return _FakeCapture([], opened=False)

    # Case 1: OBS Virtual Camera not detected at all -> must not open index 0 or 1.
    mgr_no_obs = USBCameraManager(
        device_enumerator=lambda: [(0, "TranScreen Camera"), (1, "Integrated Camera")],
        capture_factory=factory,
    )
    with pytest.raises(USBCameraError) as exc_info:
        mgr_no_obs.connect_camera(None)
    assert exc_info.value.code == "obs_not_detected"
    assert opened_indices == []

    # Case 2: OBS Virtual Camera detected at index 2, but not started in OBS.
    mgr_stopped = USBCameraManager(
        config=USBCameraConfig(verify_attempts=2, verify_delay_sec=0.01),
        device_enumerator=_sample_devices,
        capture_factory=factory,
    )
    with pytest.raises(USBCameraError) as exc_info2:
        mgr_stopped.connect_camera(2)
    assert exc_info2.value.code == "camera_unavailable"
    assert all(idx == 2 for idx in opened_indices)


def test_connect_read_prevent_duplicate_disconnect_and_reconnect() -> None:
    captures: list[_FakeCapture] = []
    frame = np.full((720, 1280, 3), 80, dtype=np.uint8)

    def factory(idx: int, _api: int):
        cap = _FakeCapture([frame] * 5)
        captures.append(cap)
        return cap

    mgr = USBCameraManager(
        config=USBCameraConfig(fps=30, verify_attempts=2, verify_delay_sec=0.01),
        device_enumerator=_sample_devices,
        capture_factory=factory,
    )

    status = mgr.connect_camera(2, width=1280, height=720, fps=30)
    assert status["connected"] is True
    assert status["camera_index"] == 2
    assert mgr.is_connected() is True

    # Prevent multiple simultaneous connections.
    with pytest.raises(USBCameraError) as exc_info:
        mgr.connect_camera(2)
    assert exc_info.value.code == "already_connected"

    ok, read_img, _ = mgr.read_frame(timeout=1.0, wait_for_new=False)
    assert ok is True and read_img is not None and read_img.shape == (720, 1280, 3)

    # Disconnect releases VideoCapture cleanly.
    disc = mgr.disconnect_camera()
    assert disc["connected"] is False
    assert mgr.is_connected() is False
    assert captures[0].released is True

    # Reconnect works after disconnect.
    status2 = mgr.connect_camera(2)
    assert status2["connected"] is True
    mgr.disconnect_camera()
    assert captures[1].released is True


def test_handles_usb_disconnection_mid_stream() -> None:
    valid = np.full((480, 640, 3), 50, dtype=np.uint8)
    # Initial verify reads 1 valid frame, then simulates USB/OBS drop with None frames.
    cap = _FakeCapture([valid, None, None, None, None, None])

    mgr = USBCameraManager(
        config=USBCameraConfig(fps=30, verify_attempts=2, verify_delay_sec=0.01, max_consecutive_failures=3),
        device_enumerator=_sample_devices,
        capture_factory=lambda _idx, _api: cap,
    )
    mgr.connect_camera(2)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and mgr.is_connected():
        time.sleep(0.05)

    assert mgr.is_connected() is False
    assert cap.released is True
    status = mgr.get_status()
    assert "lost" in status["error"].lower() or "disconnected" in status["error"].lower()


@pytest.mark.skipif(not (MODELS / "yolo11n.pt").exists(), reason="Run backend.setup_models first")
def test_live_session_real_yolo_and_bytetrack_plus_http_and_ui(isolated_data_dir, monkeypatch) -> None:
    from ultralytics.utils import ASSETS
    from backend.processing import live_camera
    from backend.operations import OPERATIONS

    base_img = cv2.resize(cv2.imread(str(ASSETS / "bus.jpg")), (480, 640))
    frames = []
    for offset in range(10):
        shift = np.float32([[1, 0, offset * 3], [0, 1, 0]])
        frames.append(cv2.warpAffine(base_img, shift, (480, 640)))

    cap = _FakeCapture(frames)
    mgr = USBCameraManager(
        config=USBCameraConfig(width=480, height=640, fps=15, verify_attempts=2, verify_delay_sec=0.01),
        device_enumerator=_sample_devices,
        capture_factory=lambda _idx, _api: cap,
    )
    session = LiveCameraSession(camera_manager=mgr)

    # Wire the test session into backend operations and local_media.
    monkeypatch.setattr(live_camera, "_SESSION", session)
    monkeypatch.setitem(OPERATIONS, "camera.list", session.list_cameras)
    monkeypatch.setitem(OPERATIONS, "camera.connect", session.connect)
    monkeypatch.setitem(OPERATIONS, "camera.disconnect", session.disconnect)
    monkeypatch.setitem(OPERATIONS, "camera.status", session.status)

    with api.HTTPServer(("127.0.0.1", 0), api.Handler) as server:
        monkeypatch.setenv("VISIONPULSE_PORT", str(server.server_port))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}"
            headers = {"X-VisionPulse": "1"}

            inv = requests.post(f"{base_url}/camera.list", headers=headers, json=[[], {}], timeout=5).json()["result"]
            assert inv["obs_detected"] is True
            assert inv["obs_index"] == 2

            conn = requests.post(
                f"{base_url}/camera.connect",
                headers=headers,
                json=[[2], {"width": 480, "height": 640, "fps": 15, "include_pose": False}],
                timeout=30,
            ).json()["result"]
            assert conn["ok"] is True

            # Wait briefly for ByteTrack to confirm real person tracks across frames.
            deadline = time.monotonic() + 15.0
            status = session.status()
            while time.monotonic() < deadline:
                status = session.status()
                if status["detection_count"] >= 1 and status["frames_processed"] >= 3 and status["track_ids"]:
                    break
                time.sleep(0.1)

            assert status["connected"] is True
            assert status["detection_count"] >= 1
            assert len(status["track_ids"]) >= 1

            # Verify signed snapshot + MJPEG endpoints serve real JPEG frames with annotations.
            snap_path = requests.post(
                f"{base_url}/camera.ticket", headers=headers, json=[["processed", True], {}], timeout=5
            ).json()["result"]
            orig_path = requests.post(
                f"{base_url}/camera.ticket", headers=headers, json=[["original", True], {}], timeout=5
            ).json()["result"]
            proc_jpg = requests.get(f"{base_url}{snap_path}", timeout=5)
            orig_jpg = requests.get(f"{base_url}{orig_path}", timeout=5)
            assert proc_jpg.status_code == 200 and proc_jpg.content.startswith(b"\xff\xd8")
            assert orig_jpg.status_code == 200 and orig_jpg.content.startswith(b"\xff\xd8")
            assert proc_jpg.content != orig_jpg.content

            stream_path = requests.post(
                f"{base_url}/camera.ticket", headers=headers, json=[["processed", False], {}], timeout=5
            ).json()["result"]
            with requests.get(f"{base_url}{stream_path}", stream=True, timeout=5) as mjpeg:
                assert mjpeg.status_code == 200
                assert "multipart/x-mixed-replace" in mjpeg.headers["Content-Type"]
                chunk = next(mjpeg.iter_content(chunk_size=1024))
                assert b"--frame" in chunk

            disc = requests.post(f"{base_url}/camera.disconnect", headers=headers, json=[[], {}], timeout=5).json()["result"]
            assert disc["ok"] is True
            assert session.status()["connected"] is False
            assert cap.released is True
        finally:
            session.disconnect()
            server.shutdown()
            thread.join()

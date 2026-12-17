"""USB mobile camera capture via OBS Virtual Camera (scrcpy + OBS Studio bridge)."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
import uuid
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

OBS_SOURCE_KEYWORDS = ("obs virtual camera", "obs-camera")
INTEGRATED_CAMERA_KEYWORDS = (
    "integrated",
    "built-in",
    "internal webcam",
    "laptop",
    "hd user facing",
    "hp truevision",
    "lenovo easycamera",
    "usb2.0 hd uvc",
    "facetime",
)

OBS_RECOVERY_STEPS = (
    "1. Connect Android phone via USB and accept 'Allow USB debugging?' on the phone. "
    "2. Start scrcpy with camera/display feed on Windows. "
    "3. Open OBS Studio, add a Window Capture source targeting scrcpy, and click 'Start Virtual Camera'. "
    "4. Click 'Refresh Cameras' in VisionPulse and select 'OBS Virtual Camera'."
)


class USBCameraError(RuntimeError):
    """Structured camera error with actionable recovery guidance."""

    def __init__(self, code: str, message: str, recovery: str = OBS_RECOVERY_STEPS) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.recovery = recovery


@dataclass(frozen=True)
class USBCameraConfig:
    """Configurable capture settings for the USB mobile camera bridge."""

    preferred_source: str = "OBS Virtual Camera"
    width: int = 1280
    height: int = 720
    fps: int = 15
    backend: str = "DSHOW"
    verify_attempts: int = 12
    verify_delay_sec: float = 0.1
    max_consecutive_failures: int = 15


def is_obs_virtual_name(name: str) -> bool:
    """Return True when the device name identifies OBS Virtual Camera."""
    lowered = name.lower()
    return any(token in lowered for token in OBS_SOURCE_KEYWORDS)


def is_integrated_camera_name(name: str) -> bool:
    """Return True when the device name identifies a built-in laptop webcam."""
    lowered = name.lower()
    return any(token in lowered for token in INTEGRATED_CAMERA_KEYWORDS)


def _vtable_call(ptr: int, index: int, restype: Any, *argtypes: Any) -> Any:
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return fn_type(vtbl[index])


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, text: str) -> "_GUID":
        parsed = uuid.UUID(text)
        data4 = (ctypes.c_ubyte * 8).from_buffer_copy(parsed.bytes[8:])
        return cls(parsed.time_low, parsed.time_mid, parsed.time_hi_version, data4)


class _VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
        ("wReserved2", wintypes.WORD),
        ("wReserved3", wintypes.WORD),
        ("val", ctypes.c_void_p),
        ("pad", ctypes.c_void_p),
    ]


def _enumerate_windows_dshow_devices() -> list[tuple[int, str]]:
    """Enumerate Windows DirectShow video input devices in OpenCV CAP_DSHOW index order."""
    if sys.platform != "win32":
        return []

    ole32 = ctypes.windll.ole32
    oleaut32 = ctypes.windll.oleaut32
    clsid_sys_enum = _GUID.from_str("{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}")
    clsid_video_cat = _GUID.from_str("{860BB310-5D01-11d0-BD3B-00A0C911CE86}")
    iid_dev_enum = _GUID.from_str("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
    iid_prop_bag = _GUID.from_str("{55272A00-42CB-11CE-8135-00AA004BB851}")

    hr_init = ole32.CoInitializeEx(None, 0)
    devices: list[tuple[int, str]] = []
    dev_enum = ctypes.c_void_p()
    enum_moniker = ctypes.c_void_p()

    try:
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid_sys_enum),
            None,
            1,
            ctypes.byref(iid_dev_enum),
            ctypes.byref(dev_enum),
        )
        if hr != 0 or not dev_enum.value:
            return []

        create_enum = _vtable_call(
            dev_enum.value,
            3,
            ctypes.c_long,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.DWORD,
        )
        hr = create_enum(dev_enum.value, ctypes.byref(clsid_video_cat), ctypes.byref(enum_moniker), 0)
        if hr != 0 or not enum_moniker.value:
            return []

        next_fn = _vtable_call(
            enum_moniker.value,
            3,
            ctypes.c_long,
            wintypes.ULONG,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(wintypes.ULONG),
        )

        idx = 0
        while True:
            moniker = ctypes.c_void_p()
            fetched = wintypes.ULONG(0)
            hr = next_fn(enum_moniker.value, 1, ctypes.byref(moniker), ctypes.byref(fetched))
            if hr != 0 or fetched.value == 0 or not moniker.value:
                break

            prop_bag = ctypes.c_void_p()
            try:
                bind_fn = _vtable_call(
                    moniker.value,
                    9,
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(_GUID),
                    ctypes.POINTER(ctypes.c_void_p),
                )
                hr_bag = bind_fn(moniker.value, None, None, ctypes.byref(iid_prop_bag), ctypes.byref(prop_bag))
                name = f"Camera Device {idx}"
                if hr_bag == 0 and prop_bag.value:
                    var = _VARIANT()
                    oleaut32.VariantInit(ctypes.byref(var))
                    read_fn = _vtable_call(
                        prop_bag.value,
                        3,
                        ctypes.c_long,
                        wintypes.LPCWSTR,
                        ctypes.POINTER(_VARIANT),
                        ctypes.c_void_p,
                    )
                    if read_fn(prop_bag.value, "FriendlyName", ctypes.byref(var), None) == 0 and var.vt == 8 and var.val:
                        name = ctypes.wstring_at(var.val)
                    oleaut32.VariantClear(ctypes.byref(var))
                devices.append((idx, name))
            finally:
                if prop_bag.value:
                    _vtable_call(prop_bag.value, 2, wintypes.ULONG)(prop_bag.value)
                _vtable_call(moniker.value, 2, wintypes.ULONG)(moniker.value)
            idx += 1
    except OSError as exc:
        logger.warning("DirectShow device enumeration failed: %s", exc)
    finally:
        if enum_moniker.value:
            _vtable_call(enum_moniker.value, 2, wintypes.ULONG)(enum_moniker.value)
        if dev_enum.value:
            _vtable_call(dev_enum.value, 2, wintypes.ULONG)(dev_enum.value)
        if hr_init in (0, 1):
            ole32.CoUninitialize()

    return devices


def _resolve_backend_flags(backend: str) -> list[tuple[str, int]]:
    """Return ordered OpenCV backend candidates for Windows DirectShow with safe fallback."""
    if sys.platform != "win32":
        return [("ANY", cv2.CAP_ANY)]
    normalized = (backend or "DSHOW").upper()
    if normalized == "DSHOW":
        return [("DSHOW", cv2.CAP_DSHOW), ("ANY", cv2.CAP_ANY)]
    if normalized == "MSMF":
        return [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)]
    return [("ANY", cv2.CAP_ANY)]


def _is_valid_frame(frame: Any) -> bool:
    return isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.size > 0


class USBCameraManager:
    """Thread-safe manager for live capture from OBS Virtual Camera."""

    def __init__(
        self,
        config: USBCameraConfig | None = None,
        *,
        device_enumerator: Callable[[], list[tuple[int, str]]] | None = None,
        capture_factory: Callable[[int, int], Any] | None = None,
    ) -> None:
        self.config = config or USBCameraConfig()
        self._enumerate_devices = device_enumerator or _enumerate_windows_dshow_devices
        self._capture_factory = capture_factory or (lambda idx, api: cv2.VideoCapture(idx, api))

        self._lock = threading.RLock()
        self._frame_condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._cap: Any = None

        self._connected = False
        self._camera_index: int | None = None
        self._camera_name: str = ""
        self._active_backend: str = ""
        self._resolution: tuple[int, int] = (self.config.width, self.config.height)
        self._target_fps: int = self.config.fps
        self._capture_fps: float = 0.0
        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._last_read_seq: int = 0
        self._last_frame_ts: float = 0.0
        self._last_error: str = ""
        self._last_recovery: str = ""

    def list_cameras(self) -> list[dict[str, Any]]:
        """Enumerate available camera devices and flag OBS Virtual Camera vs blocked webcams."""
        raw_devices = self._enumerate_devices()
        devices: list[dict[str, Any]] = []
        for idx, name in raw_devices:
            obs = is_obs_virtual_name(name)
            integrated = is_integrated_camera_name(name) and not obs
            devices.append(
                {
                    "index": int(idx),
                    "name": name,
                    "is_obs_virtual": obs,
                    "is_integrated": integrated,
                    "selectable": not integrated,
                    "status": (
                        "OBS Virtual Camera (Recommended)"
                        if obs
                        else ("Blocked (Laptop Webcam)" if integrated else "External / Virtual Device")
                    ),
                }
            )
        return devices

    def _find_device(self, camera_index: int | None) -> dict[str, Any]:
        devices = self.list_cameras()
        if camera_index is None:
            for dev in devices:
                if dev["is_obs_virtual"]:
                    return dev
            raise USBCameraError(
                "obs_not_detected",
                "OBS Virtual Camera was not detected by OpenCV/DirectShow.",
                OBS_RECOVERY_STEPS,
            )

        for dev in devices:
            if dev["index"] == int(camera_index):
                if dev["is_integrated"]:
                    raise USBCameraError(
                        "integrated_blocked",
                        f"Refused to open '{dev['name']}' (index {camera_index}): the laptop's built-in webcam is disabled.",
                        "Select 'OBS Virtual Camera' instead. " + OBS_RECOVERY_STEPS,
                    )
                return dev

        if not devices:
            raise USBCameraError(
                "no_devices",
                "No DirectShow camera devices were detected.",
                OBS_RECOVERY_STEPS,
            )
        raise USBCameraError(
            "invalid_index",
            f"Camera index {camera_index} was not found among detected devices.",
            "Click 'Refresh Cameras' and select 'OBS Virtual Camera'.",
        )

    def _open_and_verify(
        self,
        camera_index: int,
        width: int,
        height: int,
        fps: int,
        backend: str,
        is_obs: bool,
    ) -> tuple[Any, str, np.ndarray]:
        last_reason = "Could not open camera stream."
        for backend_name, api_flag in _resolve_backend_flags(backend):
            cap = None
            try:
                cap = self._capture_factory(camera_index, api_flag)
            except Exception as exc:
                last_reason = f"OpenCV backend {backend_name} failed: {exc}"
                continue

            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                if is_obs:
                    last_reason = (
                        f"OBS Virtual Camera (index {camera_index}) is registered but not started, "
                        "or is already in use by another application."
                    )
                else:
                    last_reason = f"Camera index {camera_index} could not be opened (not started or already in use)."
                continue

            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
                cap.set(cv2.CAP_PROP_FPS, float(fps))
            except Exception:
                pass

            first_frame: np.ndarray | None = None
            for _ in range(max(1, self.config.verify_attempts)):
                ret, frame = cap.read()
                if ret and _is_valid_frame(frame):
                    first_frame = frame
                    break
                time.sleep(self.config.verify_delay_sec)

            if first_frame is not None:
                return cap, backend_name, first_frame

            cap.release()
            last_reason = (
                f"Camera index {camera_index} opened via {backend_name} but produced no valid video frames."
            )

        recovery = (
            "Open OBS Studio, verify scrcpy Window Capture shows your Android phone feed, and click 'Start Virtual Camera'. "
            "If OBS Virtual Camera is already started, close any other app using it."
            if is_obs
            else OBS_RECOVERY_STEPS
        )
        raise USBCameraError("camera_unavailable", last_reason, recovery)

    def connect_camera(
        self,
        camera_index: int | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Connect to the selected non-integrated camera, verify frames, and start capture thread."""
        target_w = int(width or self.config.width)
        target_h = int(height or self.config.height)
        target_fps = max(1, min(60, int(fps or self.config.fps)))
        target_backend = backend or self.config.backend

        with self._lock:
            if self._connected:
                raise USBCameraError(
                    "already_connected",
                    f"Camera '{self._camera_name}' (index {self._camera_index}) is already connected.",
                    "Click 'Disconnect Camera' before connecting another camera.",
                )

            device = self._find_device(camera_index)
            cap, active_backend, first_frame = self._open_and_verify(
                device["index"],
                target_w,
                target_h,
                target_fps,
                target_backend,
                device["is_obs_virtual"],
            )

            self._cap = cap
            self._connected = True
            self._camera_index = device["index"]
            self._camera_name = device["name"]
            self._active_backend = active_backend
            self._target_fps = target_fps
            self._resolution = (int(first_frame.shape[1]), int(first_frame.shape[0]))
            self._latest_frame = first_frame.copy()
            self._frame_seq = 1
            self._last_read_seq = 0
            self._last_frame_ts = time.monotonic()
            self._capture_fps = 0.0
            self._last_error = ""
            self._last_recovery = ""
            self._stop_event.clear()

            self._capture_thread = threading.Thread(
                target=self._capture_loop,
                name="visionpulse-usb-capture",
                daemon=True,
            )
            self._capture_thread.start()
            return self.get_status()

    def _capture_loop(self) -> None:
        failures = 0
        fps_window_start = time.monotonic()
        fps_frames = 0
        min_interval = 1.0 / max(1, self._target_fps)

        while not self._stop_event.is_set():
            tick_start = time.monotonic()
            with self._lock:
                cap = self._cap
                connected = self._connected
            if not connected or cap is None:
                break

            try:
                ret, frame = cap.read()
            except Exception as exc:
                ret, frame = False, None
                logger.warning("USB camera read raised %s: %s", type(exc).__name__, exc)

            if ret and _is_valid_frame(frame):
                failures = 0
                fps_frames += 1
                now = time.monotonic()
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._last_frame_ts = now
                    self._resolution = (int(frame.shape[1]), int(frame.shape[0]))
                    if now - fps_window_start >= 1.0:
                        self._capture_fps = round(fps_frames / (now - fps_window_start), 1)
                        fps_window_start = now
                        fps_frames = 0
                    self._frame_condition.notify_all()
            else:
                failures += 1
                if failures >= self.config.max_consecutive_failures:
                    with self._lock:
                        self._last_error = (
                            "Camera feed lost (empty or failed frame reads). "
                            "Phone USB cable may be disconnected or OBS Virtual Camera was stopped."
                        )
                        self._last_recovery = OBS_RECOVERY_STEPS
                        self._connected = False
                        self._stop_event.set()
                        if self._cap is not None:
                            try:
                                self._cap.release()
                            except Exception:
                                pass
                            self._cap = None
                        self._frame_condition.notify_all()
                    break
                time.sleep(0.03)
                continue

            elapsed = time.monotonic() - tick_start
            remaining = min_interval - elapsed
            if remaining > 0.002:
                self._stop_event.wait(remaining)

    def is_connected(self) -> bool:
        """Return True when the camera capture session is active."""
        with self._lock:
            return bool(self._connected and self._cap is not None)

    def read_frame(self, timeout: float = 1.0, wait_for_new: bool = True) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        """Read the latest captured frame cleanly without blocking on stale buffers."""
        with self._lock:
            if not self._connected:
                return False, None, {
                    "error": self._last_error or "Camera is not connected.",
                    "recovery": self._last_recovery or OBS_RECOVERY_STEPS,
                }

            if wait_for_new and self._frame_seq <= self._last_read_seq:
                self._frame_condition.wait(timeout=max(0.05, float(timeout)))

            if not self._connected:
                return False, None, {
                    "error": self._last_error or "Camera disconnected while reading frame.",
                    "recovery": self._last_recovery or OBS_RECOVERY_STEPS,
                }

            if self._latest_frame is None:
                return False, None, {
                    "error": "No frame received from camera yet.",
                    "recovery": OBS_RECOVERY_STEPS,
                }

            self._last_read_seq = self._frame_seq
            return True, self._latest_frame.copy(), {
                "seq": self._frame_seq,
                "resolution": list(self._resolution),
                "capture_fps": self._capture_fps,
            }

    def disconnect_camera(self) -> dict[str, Any]:
        """Stop the capture thread and release VideoCapture resources."""
        with self._lock:
            self._stop_event.set()
            thread = self._capture_thread
            cap = self._cap
            self._connected = False
            self._cap = None
            self._capture_thread = None
            self._latest_frame = None
            self._capture_fps = 0.0
            self._frame_condition.notify_all()

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        """Return current connection metadata and any recent error."""
        with self._lock:
            return {
                "connected": self._connected,
                "camera_index": self._camera_index,
                "camera_name": self._camera_name,
                "backend": self._active_backend,
                "resolution": list(self._resolution),
                "target_fps": self._target_fps,
                "capture_fps": self._capture_fps,
                "frame_seq": self._frame_seq,
                "error": self._last_error,
                "recovery": self._last_recovery,
            }


_DEFAULT_MANAGER = USBCameraManager()


def list_cameras() -> list[dict[str, Any]]:
    """List detected camera devices using the shared USB camera manager."""
    return _DEFAULT_MANAGER.list_cameras()


def connect_camera(
    camera_index: int | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """Connect to the selected camera (or OBS Virtual Camera when None) on the shared manager."""
    return _DEFAULT_MANAGER.connect_camera(
        camera_index,
        width=width,
        height=height,
        fps=fps,
        backend=backend,
    )


def read_frame(timeout: float = 1.0, wait_for_new: bool = True) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
    """Read the latest captured frame from the shared USB camera manager."""
    return _DEFAULT_MANAGER.read_frame(timeout=timeout, wait_for_new=wait_for_new)


def is_connected() -> bool:
    """Return True if the shared USB camera manager is connected."""
    return _DEFAULT_MANAGER.is_connected()


def disconnect_camera() -> dict[str, Any]:
    """Disconnect the shared USB camera manager and release OpenCV resources."""
    return _DEFAULT_MANAGER.disconnect_camera()


def get_camera_status() -> dict[str, Any]:
    """Return connection status from the shared USB camera manager."""
    return _DEFAULT_MANAGER.get_status()

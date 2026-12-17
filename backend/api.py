"""Loopback-only VisionPulse API. Serialize requests to protect CSV writes."""
import json
import logging
import os
import threading
import tempfile
import mmap
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as HTTPServer
from pathlib import Path
from urllib.parse import unquote

import cv2
import pandas as pd

from backend import config_manager, database
from backend.storage import data_manager
from backend.processing import video_validator
from backend.processing import jobs, live_camera
from backend.storage import local_media
from backend.operations import OPERATIONS, parse_arguments


def bootstrap():
    config_manager.ensure_directories()
    data_manager.ensure_csv_files()
    database.connect(config_manager.DATA_DIR, data_manager.CSV_SCHEMAS)
    config_manager.load_settings()
    for video in data_manager.list_videos().itertuples():
        if video.status == "Processing":
            data_manager.update_video_record(video.video_id, {"status":"Interrupted"})


def _extract_preview_frame(video_path: Path) -> bytes | None:
    if not video_path.is_file():
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        ok_enc, buf = cv2.imencode(".jpg", frame)
        return bytes(buf) if ok_enc else None
    finally:
        cap.release()


def encode(value):
    if isinstance(value, pd.DataFrame):
        return {"table": json.loads(value.to_json(orient="split", date_format="iso"))}
    return {"result": value}


POST_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # Never log signed URLs, video filenames or request arguments.
        pass

    def do_GET(self):
        try:
            local_media.serve(self)
        except (ConnectionError,TimeoutError):
            pass
        except (ValueError,OSError):
            self.reply(400)

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def reply(self, status, payload=b"", mime="application/octet-stream"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def event(self, obj):
        self.wfile.write((json.dumps(obj, default=str) + "\n").encode())

    def media(self, video_id, kind):
        video = data_manager.get_video(video_id)
        if not video or kind not in {"original", "processed", "preview"}:
            return self.reply(404)
        processed = kind == "processed"
        path = Path(video["processed_path" if processed else "file_path"]).resolve()
        folder = config_manager.PROCESSED_DIR if processed else config_manager.UPLOADS_DIR
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            return self.reply(404)
        if kind == "preview":
            return self.reply(200, _extract_preview_frame(path) or b"", "image/jpeg")
        with path.open("rb") as source:
            self.send_response(200)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            shutil.copyfileobj(source, self.wfile)

    def do_POST(self):
        # Auth endpoints: skip X-VisionPulse check, handle directly
        if self.path == "/auth.login":
            return self._handle_auth_login()
        if self.path == "/auth.logout":
            return self._handle_auth_logout()
        if self.path == "/auth.me":
            return self._handle_auth_me()
        if self.path in ("/jobs.control", "/jobs.status", "/camera.list", "/camera.connect",
                         "/camera.disconnect", "/camera.status", "/camera.ticket"):
            return self.handle_post()
        with POST_LOCK:
            self.handle_post()

    def _handle_auth_login(self):
        """POST /auth.login {email, password} -> {success, message} or {error}"""
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 <= size <= 16 * 1024**2:
                return self.reply(400, json.dumps({"error": "Request too large"}).encode(),
                                  "application/x-ndjson")
            body = self.rfile.read(size)
            data = json.loads(body)
            email = data.get("email", "").strip()
            password = data.get("password", "")
            if not email or not password:
                return self.reply(400, json.dumps({"error": "Email and password required"}).encode(),
                                  "application/x-ndjson")
            user = database.authenticate_user(email, password)
            if user is None:
                return self.reply(401, json.dumps({"error": "Invalid credentials"}).encode(),
                                  "application/x-ndjson")
            # Create session: store user email in a signed cookie-like token via session state
            # We'll set a simple session token as a response-only mechanism;
            # the frontend checks st.session_state["vp_user"] after page load.
            # Here we just return the user info (without password hash).
            return self.reply(200, json.dumps({
                "success": True,
                "email": user["email"],
                "authenticated": True
            }).encode(), "application/x-ndjson")
        except (ValueError, json.JSONDecodeError) as e:
            return self.reply(400, json.dumps({"error": str(e)}).encode(),
                              "application/x-ndjson")

    def _handle_auth_logout(self):
        """POST /auth.logout -> success"""
        # Clear any stored session state on the server side if needed
        # For file-based: remove _users entry match or just reset
        # For the frontend, we rely on clearing st.session_state["vp_user"]
        # Respond with success so the frontend can redirect
        return self.reply(200, json.dumps({"success": True, "message": "Logged out"}).encode(),
                          "application/x-ndjson")

    def _handle_auth_me(self):
        """GET /auth.me -> current user or 401"""
        # For HTTP GET, we need to read the query or body differently
        # Since Streamlit frontend uses POST for login, we'll check session via a different mechanism
        # For now, return 401 to force login; the frontend will check session state
        return self.reply(401, json.dumps({"error": "Not authenticated"}).encode(),
                          "application/x-ndjson")

    def _auth_required(self, fn):
        """Decorator-like check: if path is an auth endpoint, skip X-VisionPulse check."""
        # Auth endpoints are exempt from X-VisionPulse check
        return fn()

    def handle_post(self):
        # Allow auth endpoints without X-VisionPulse header
        if self.path in ("/auth.login", "/auth.logout", "/auth.me"):
            pass  # handle separately below
        elif self.headers.get("X-VisionPulse") != "1" or self.headers.get("Origin"):
            return self.reply(403)
        name = self.path[1:]
        if name not in OPERATIONS and name not in {"upload", "media"}:
            return self.reply(404)

        try:
            size = int(self.headers.get("Content-Length", "0"))
            limit = 500 if name == "upload" else 16
            if not 0 <= size <= limit * 1024**2:
                return self.reply(413)
            if name == "upload":
                filename = Path(unquote(self.headers.get("X-Filename", ""))).name
                if not filename:
                    return self.reply(400)
                if not size:
                    return self.stream_result(name,[filename,b""],{})
                with tempfile.TemporaryFile(dir=config_manager.UPLOADS_DIR) as tmp:
                    remaining = size
                    while remaining:
                        chunk = self.rfile.read(min(remaining,1024*1024))
                        if not chunk:
                            return self.reply(400)
                        tmp.write(chunk)
                        remaining -= len(chunk)
                    tmp.flush()
                    with mmap.mmap(tmp.fileno(),0,access=mmap.ACCESS_READ) as payload:
                        return self.stream_result(name,[filename,payload],{})
            else:
                args, kwargs = parse_arguments(name, self.rfile.read(size))
        except ValueError as error:
            if name=="config_manager.save_settings":
                return self.reply(200,json.dumps({"error":str(error)}).encode(),"application/x-ndjson")
            return self.reply(400)
        except (TypeError, AttributeError, OSError):
            return self.reply(400)

        if name == "media":
            return self.media(*args)
        self.stream_result(name, args, kwargs)

    def stream_result(self, name, args, kwargs):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        try:
            if jobs.busy() and name in {"video_processor.process_video", "data_manager.delete_video",
                    "data_manager.reset_all_csvs","config_manager.clear_storage_directories",
                    "sessions.remove","sessions.modify","upload","config_manager.save_settings",
                    "config_manager.reset_settings","report_generator.export_report_json",
                    "report_generator.export_report_csv","notification_manager.clear_notifications",
                    "notification_manager.mark_all_as_read","notification_manager.mark_as_read",
                    "notification_manager.add_notification","config_manager.save_app_state"}:
                self.event({"error":"Finish or stop the active analysis before changing local data."})
                return
            if name == "video_processor.process_video":
                kwargs["progress_callback"] = lambda *values: self.event({"progress": values})
            operation = video_validator.ingest_uploaded_video if name == "upload" else OPERATIONS[name]
            result = operation(*args, **kwargs)
            if name.startswith("report_generator.export_"):
                result = (result[0].name, result[1])
            self.event(encode(result))
        except Exception as exc:
            logging.error("Failed operation %s (%s)", name, type(exc).__name__)
            self.event({"error":"Local operation failed. Check settings, disk space and the backend log."})


if __name__ == "__main__":
    bootstrap()
    logging.basicConfig(level=logging.ERROR,handlers=[RotatingFileHandler(
        config_manager.DATA_DIR/"analysis.log",maxBytes=1000000,backupCount=2)])
    with HTTPServer(("127.0.0.1", int(os.getenv("VISIONPULSE_PORT", "8765"))), Handler) as server:
        print(f"VisionPulse listening on {server.server_address}")
        try:
            server.serve_forever()
        finally:
            live_camera.disconnect()

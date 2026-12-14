"""Loopback-only VisionPulse API. Serialize requests to protect CSV writes."""
import json
import logging
import os
import re
import shutil
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote

import cv2
import pandas as pd

from backend import config_manager, data_manager, video_validator
from backend.operations import OPERATIONS, parse_arguments


def bootstrap():
    config_manager.ensure_directories()
    config_manager.load_settings()
    data_manager.ensure_csv_files()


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


class Handler(BaseHTTPRequestHandler):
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
        if self.headers.get("X-VisionPulse") != "1" or self.headers.get("Origin"):
            return self.reply(403)
        name = self.path[1:]
        if name not in OPERATIONS and name not in {"upload", "media"}:
            return self.reply(404)

        try:
            size = int(self.headers.get("Content-Length", "0"))
            limit = 500 if name == "upload" else 16
            if not 0 <= size <= limit * 1024**2:
                return self.reply(413)
            body = self.rfile.read(size)
            if name == "upload":
                filename = Path(unquote(self.headers.get("X-Filename", ""))).name
                if not filename:
                    return self.reply(400)
                args, kwargs = [filename, body], {}
            else:
                args, kwargs = parse_arguments(name, body)
        except (TypeError, ValueError):
            return self.reply(400)

        if name == "media":
            return self.media(*args)
        self.stream_result(name, args, kwargs)

    def stream_result(self, name, args, kwargs):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        try:
            if name == "video_processor.process_video":
                kwargs["progress_callback"] = lambda *values: self.event({"progress": values})
            operation = video_validator.ingest_uploaded_video if name == "upload" else OPERATIONS[name]
            result = operation(*args, **kwargs)
            if name.startswith("report_generator.export_"):
                result = (result[0].name, result[1])
            self.event(encode(result))
        except Exception:
            logging.exception("Failed operation %s", name)
            self.event({"error": name})


if __name__ == "__main__":
    bootstrap()
    with HTTPServer(("127.0.0.1", int(os.getenv("VISIONPULSE_PORT", "8765"))), Handler) as server:
        print(f"VisionPulse listening on {server.server_address}")
        server.serve_forever()

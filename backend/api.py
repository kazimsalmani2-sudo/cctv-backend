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

from backend import (analytics, config_manager, data_manager, notification_manager,
                     report_generator, video_processor, video_validator)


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



OPERATIONS = {
    "health": lambda: True,
    "analytics.get_activity_timeline": analytics.get_activity_timeline,
    "analytics.get_brightness_analysis": analytics.get_brightness_analysis,
    "analytics.get_motion_event_distribution": analytics.get_motion_event_distribution,
    "analytics.get_motion_over_time": analytics.get_motion_over_time,
    "analytics.get_overview_kpis": analytics.get_overview_kpis,
    "analytics.get_processing_history": analytics.get_processing_history,
    "analytics.get_processing_statistics": analytics.get_processing_statistics,
    "analytics.get_video_duration_comparison": analytics.get_video_duration_comparison,
    "config_manager.clear_storage_directories": config_manager.clear_storage_directories,
    "config_manager.load_app_state": config_manager.load_app_state,
    "config_manager.load_settings": config_manager.load_settings,
    "config_manager.reset_settings": config_manager.reset_settings,
    "config_manager.resolutions": lambda: list(config_manager.RESOLUTION_OPTIONS),
    "config_manager.save_app_state": config_manager.save_app_state,
    "config_manager.save_settings": config_manager.save_settings,
    "config_manager.utc_now_iso": config_manager.utc_now_iso,
    "data_manager.delete_video": data_manager.delete_video,
    "data_manager.get_video": data_manager.get_video,
    "data_manager.list_videos": data_manager.list_videos,
    "data_manager.load_csv": data_manager.load_csv,
    "data_manager.load_processing_summary_json": data_manager.load_processing_summary_json,
    "data_manager.reset_all_csvs": data_manager.reset_all_csvs,
    "notification_manager.add_notification": notification_manager.add_notification,
    "notification_manager.categories": lambda: notification_manager.NOTIFICATION_CATEGORIES,
    "notification_manager.clear_notifications": notification_manager.clear_notifications,
    "notification_manager.get_notifications": notification_manager.get_notifications,
    "notification_manager.get_unread_count": notification_manager.get_unread_count,
    "notification_manager.mark_all_as_read": notification_manager.mark_all_as_read,
    "notification_manager.mark_as_read": notification_manager.mark_as_read,
    "report_generator.answer_rule_based_question": report_generator.answer_rule_based_question,
    "report_generator.build_rule_based_report": report_generator.build_rule_based_report,
    "report_generator.export_report_csv": report_generator.export_report_csv,
    "report_generator.export_report_json": report_generator.export_report_json,
    "video_processor.process_video": video_processor.process_video,
}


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
        upload = name == "upload"
        if not upload and name not in OPERATIONS and name != "media":
            return self.reply(404)
        limit = 500 if upload else 16
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 <= size <= limit * 1024**2:
            return self.reply(413)
        body = self.rfile.read(size)
        if not upload:
            try:
                args, kwargs = json.loads(body)
                if not isinstance(args, list) or not isinstance(kwargs, dict):
                    raise ValueError
                if name in {"data_manager.load_processing_summary_json", "data_manager.delete_video"}:
                    if not re.fullmatch(r"[\w-]+", args[0]):
                        raise ValueError
                if name.startswith("report_generator.export_") and (len(args) != 1 or kwargs):
                    raise ValueError
            except (TypeError, ValueError, IndexError, KeyError):
                return self.reply(400)
            if name == "media":
                return self.media(*args)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        try:
            if upload:
                filename = Path(unquote(self.headers["X-Filename"])).name
                result = video_validator.ingest_uploaded_video(filename, body)
            else:
                if name == "video_processor.process_video":
                    kwargs["progress_callback"] = lambda *values: self.event({"progress": values})
                result = OPERATIONS[name](*args, **kwargs)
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

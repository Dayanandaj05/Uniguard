"""The operator interface: status over a WebSocket, a video stream and a small JSON API.

Listens on 127.0.0.1 only. Requests that name another host, or come from another web page, are refused,
so a page open in the same browser cannot read the camera or press buttons.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.live import presets
from src.common.reliability import violence_reliability
from src.common.paths import redact_paths
from src.web import data, overlay
from src.live import demo_videos
from src.web.jobs import Refused, ReviewJobs
from src.rules.zones import CameraRules, load as load_rules, save as save_rules, validate

STATIC = Path(__file__).resolve().parent / "static"
LOCAL = ("127.0.0.1", "localhost")
EVIDENCE = ("clip", "key_frame", "person", "person2", "heatmap")


class Verdict(BaseModel):
    verdict: str
    reviewer: str = ""


class Scene(BaseModel):
    scene: int = 0
    reset: bool = False


class Area(BaseModel):
    polygon: list[list[float]] | None = None


class Operator:
    """What the pages read: one engine (or none, for review only), its incident log and the review jobs."""

    def __init__(self, engine: Any, store: Any, jobs: ReviewJobs, cfg: dict[str, Any], thresholds: dict[str, float],
                 model_name: str, violence_name: str) -> None:
        self.engine, self.store, self.jobs, self.cfg = engine, store, jobs, cfg
        self.thresholds, self.model_name, self.violence_name = thresholds, model_name, violence_name
        self._frame_seen: tuple[float | None, float] = (None, 0.0)  # newest frame stamp, and when it was first seen

    def camera_busy(self) -> bool:
        return self.engine is not None and self.engine.camera_state() not in ("ENDED", "STOPPED")

    def status(self) -> dict[str, Any]:
        if self.engine is None:
            return {"state": "NO CAMERA", "level": None, "camera": self.cfg["camera"]["name"], "source": None,
                    "decision": None, "delay_s": None, "decision_age_s": None, "current_incident": None}
        status = self.engine.status()
        status.pop("workers", None)
        return status

    def suspicious(self) -> str:
        """The experimental suspicious-activity mode of the camera: off, person or shop."""
        return "off" if self.engine is None else self.engine.rules.rules.suspicious

    def snapshot(self) -> dict[str, Any]:
        """One message for the Monitor screen."""
        status = self.status()
        now = time.monotonic()
        if self.engine is not None:
            stamp = None if self.engine.latest is None else self.engine.latest[0]
            if stamp != self._frame_seen[0]:
                self._frame_seen = (stamp, now)
            status["people"] = len(self.engine.latest_people)
            status["frame_age_s"] = None if stamp is None else round(now - self._frame_seen[1], 1)
        current = status.get("current_incident")
        history = [] if self.engine is None else list(self.engine.history)
        return {"server_time": time.strftime("%H:%M:%S"), "status": status,
                "current": None if current is None else self.store.get(current),
                "recent": self.store.recent(8),
                "open": [] if self.engine is None else status.get("open_incidents", []),
                "history": [{"ago": round(now - h["wall"], 1), "violence": h["violence"], "fall": h["fall"],
                             "suspicious": h["suspicious"], "help": h.get("help", 0.0)}
                            for h in history if now - h["wall"] <= 75],  # the screen shows one minute
                "thresholds": {k: v for k, v in (self.thresholds | {"fall": self.thresholds.get("fall_video", self.thresholds.get("fall"))}).items()
                               if k != "suspicious" or self.suspicious() != "off"},
                "review_job": None if self.jobs.running() is None
                else self.jobs.running().view()}

    def frame(self, skeleton: bool, heat: bool, faces: bool, boxes: bool = True, zones: bool = True) -> bytes | None:
        """The current picture as JPEG, or None when there is no live picture to show."""
        engine = self.engine
        if engine is None or engine.latest is None or engine.camera_state() in ("OFFLINE", "STOPPED"):
            return None
        ts, picture = engine.latest
        flagged = {t: i.level for i in list(engine.incidents.open.values()) for t in i.people}
        heatmap = None
        if heat and engine.live_heat is not None and ts - engine.live_heat[0] <= 10.0:
            heatmap = engine.live_heat[1]
        img = overlay.draw(picture, dict(engine.latest_people), flagged, skeleton, faces, heatmap, boxes=boxes,
                           marks=getattr(engine, "latest_marks", None))
        for zone in engine.rules.rules.zones if zones else []:
            points = np.array([[x * img.shape[1], y * img.shape[0]] for x, y in zone.polygon], np.int32)
            cv2.polylines(img, [points], True, (240, 240, 240), 1, cv2.LINE_AA)
            if zone.name != "zone":  # an unnamed zone needs no label
                cv2.putText(img, zone.name, tuple(points[0] + (3, -4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (240, 240, 240), 1, cv2.LINE_AA)
        if img.shape[1] > 1280:
            img = cv2.resize(img, (1280, round(img.shape[0] * 1280 / img.shape[1])))
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpg.tobytes() if ok else None

    def system(self) -> dict[str, Any]:
        engine = self.engine
        status = None if engine is None else engine.status()
        speed = {}
        if engine is not None:
            for key, label in (("track", "Finding and following people, per frame"),
                               ("signs", "Distress signs, per frame"), ("violence", "Violence, per window"),
                               ("fall_video", "Falls (video model), per window"),
                               ("suspicious", "Suspicious activity, per window"), ("delay", "Window end to decision"),
                               ("explain", "Heatmap, per alert")):
                values = list(engine.timings.get(key, ()))[-200:]
                if values:
                    speed[label] = {"typical_s": round(float(np.median(values)), 3),
                                    "slow_s": round(float(np.percentile(values, 95)), 3)}
        return {"camera": self.cfg["camera"]["name"], "source": None if status is None else status["source"],
                "state": "NO CAMERA" if status is None else status["state"],
                "models": {"Person detector": "YOLOv8n-pose with DeepSORT", "Violence": self.violence_name,
                           **data.module_names(self.model_name, self.suspicious()), "Model set": self.model_name},
                "workers": {} if status is None else status["workers"],
                "counts": {} if status is None else status["counts"],
                "dropped": {} if status is None else status["dropped"], "speed": speed,
                "uptime_s": None if status is None else status["uptime_s"],
                "storage": {"used_mb": round(self.store.used_mb(), 1), "limit_mb": self.cfg["storage"]["max_total_mb"],
                            "keep_days": self.cfg["storage"]["max_age_days"]},
                "settings": {"thresholds": self.thresholds, "windows": self.cfg["windows"],
                             "incidents": self.cfg["incidents"], "telegram": self.cfg["telegram"],
                             "evidence": self.cfg["evidence"], "health": self.cfg["health"]},
                "papers": data.PAPERS}


def create_app(op: Operator, allowed_hosts: tuple[str, ...] = LOCAL) -> FastAPI:
    app = FastAPI(title="UniGuard", docs_url=None, redoc_url=None, openapi_url=None)

    def local(headers: Any) -> bool:
        host = (headers.get("host") or "").rsplit(":", 1)[0]
        origin = headers.get("origin")
        return host in allowed_hosts and (origin is None or urlsplit(origin).netloc == headers.get("host"))

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if not local(request.headers):
            return JSONResponse({"detail": "Only this computer may use UniGuard."}, status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(Exception)
    async def plain_error(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": redact_paths(f"Something went wrong ({type(exc).__name__}).")}, status_code=500)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        if not local(socket.headers):
            await socket.close(code=1008)
            return
        await socket.accept()
        try:
            while True:
                message = await asyncio.to_thread(op.snapshot)
                await socket.send_text(json.dumps(message, default=float))
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, RuntimeError):
            return

    @app.get("/video.mjpg")
    async def video(request: Request, skeleton: bool = False, heat: bool = False, blur: bool = False,
                    fps: int = 12, boxes: bool = True, zones: bool = True) -> StreamingResponse:
        pause = 1 / min(max(fps, 1), 30)

        async def stream() -> AsyncIterator[bytes]:
            shown, began = None, 0.0
            while not await request.is_disconnected():
                newest = op.engine.latest[0] if op.engine is not None and op.engine.latest is not None else None
                # A browser shows a part only when the next one arrives, so a still picture is sent again twice a second.
                if fps > 12 and newest is not None and newest == shown and time.monotonic() - began < 0.5 \
                        and op.engine.camera_state() not in ("OFFLINE", "STOPPED"):
                    await asyncio.sleep(0.005)  # smooth playback: wait for the next picture, never send one twice
                    continue
                shown = newest
                began = time.monotonic()
                jpg = await asyncio.to_thread(op.frame, skeleton, heat, blur, boxes, zones)
                if jpg is None:
                    return  # no picture: the page shows that it is offline and asks again later
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpg), jpg)
                await asyncio.sleep(pause if fps <= 12 else max(0.0, pause - (time.monotonic() - began) - 0.004))

        return StreamingResponse(stream(), media_type="multipart/x-mixed-replace; boundary=frame")

    def rules_path() -> Path:
        path = op.cfg["camera"].get("rules")
        if path is None:
            raise HTTPException(409, "This camera has no settings file.")
        return Path(path)

    @app.get("/api/camera/frame.jpg")
    def camera_frame() -> Response:
        engine = op.engine
        if engine is None or engine.latest is None:
            raise HTTPException(404, "There is no camera picture to draw on yet.")
        ok, jpg = cv2.imencode(".jpg", engine.latest[1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(jpg.tobytes(), media_type="image/jpeg")

    @app.get("/api/camera/presets")
    def camera_presets() -> dict[str, Any]:
        return presets.table(presets.file_for(op.thresholds))

    @app.get("/api/camera/rules")
    def camera_rules() -> dict[str, Any]:
        return asdict(load_rules(rules_path()))

    @app.put("/api/camera/rules")
    async def set_camera_rules(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise TypeError
            rules = validate(body)
        except (ValueError, TypeError) as err:
            raise HTTPException(422, str(err) if isinstance(err, ValueError) else "These settings are not valid.")
        save_rules(rules_path(), rules)
        if op.engine is not None:
            op.engine.set_rules(rules)
        return asdict(rules)

    @app.get("/api/incidents")
    def incidents(module: str = "", level: str = "", review: str = "") -> list[dict[str, Any]]:
        rows = op.store.recent(500)
        if module:
            rows = [r for r in rows if r["module"] == module]
        if level:
            rows = [r for r in rows if r["level"] == level]
        if review:
            rows = [r for r in rows if (r["review"] or "unreviewed") == review]
        return rows[:200]

    def existing(incident: int) -> dict[str, Any]:
        row = op.store.get(incident)
        if row is None:
            raise HTTPException(404, "There is no incident with that number.")
        return row

    @app.get("/api/incidents/{incident}")
    def incident(incident: int) -> dict[str, Any]:
        row = existing(incident)
        folder = op.store.evidence_folder(incident)
        row["files"] = {k: (folder / v).is_file() for k, v in row["evidence"].items()}
        row["reliability"] = (violence_reliability(row["peak_score"], row["model_version"])
                              if row["module"] == "Violence" else None)
        return row

    @app.get("/api/incidents/{incident}/export")
    def export(incident: int) -> JSONResponse:
        """The whole record: the alert, its limit, model and settings, evidence checksums, review and every change."""
        row = dict(existing(incident), history=op.store.history(incident))
        return JSONResponse(row, headers={"Content-Disposition": f'attachment; filename="incident-{incident}.json"'})

    @app.post("/api/incidents/{incident}/acknowledge")
    def acknowledge(incident: int) -> dict[str, Any]:
        existing(incident)
        op.store.acknowledge(incident)
        return op.store.get(incident)

    @app.post("/api/incidents/{incident}/review")
    def review(incident: int, body: Verdict) -> dict[str, Any]:
        existing(incident)
        try:
            op.store.review(incident, body.verdict, body.reviewer)
        except ValueError:
            raise HTTPException(422, 'The verdict must be "confirmed" or "false alarm".')
        return op.store.get(incident)

    @app.get("/api/incidents/{incident}/file/{name}")
    def evidence(incident: int, name: str) -> FileResponse:
        row = existing(incident)
        if name not in EVIDENCE or name not in row["evidence"]:
            raise HTTPException(404, "This incident has no such file.")
        path = op.store.evidence_folder(incident) / Path(row["evidence"][name]).name
        if not path.is_file():
            raise HTTPException(404, "This file has been deleted to save space.")
        return FileResponse(path)

    @app.post("/api/demo")
    def demo(body: Scene) -> dict[str, Any]:
        """Demo mode only: start a scene, or reset (first scene, empty incident list)."""
        if op.engine is None:
            raise HTTPException(409, "Only demo mode has scenes.")
        try:
            op.engine.jump(body.scene, body.reset)
        except ValueError as err:
            raise HTTPException(409, str(err))
        return {"scene": body.scene}

    @app.get("/api/demo/state")
    def demo_state() -> dict[str, Any]:
        """Demo mode only: the scene on screen and what it has raised."""
        return op.status()

    @app.post("/api/demo/videos")
    def add_video(file: UploadFile = File(...)) -> dict[str, Any]:
        """Demo mode only: play a video from this computer as if it were the camera."""
        if op.engine is None or not getattr(op.engine.source, "stay", False):
            raise HTTPException(409, "Videos can only be added in the demo.")
        try:
            video = demo_videos.save(file.filename or "video", file.file, op.store.folder / "uploads")
        except demo_videos.Refused as err:
            raise HTTPException(422, str(err))
        items = op.engine.source.items
        scene = next((n for n, i in enumerate(items) if i.get("key") == video.key), None)
        if scene is None:
            scene = op.engine.source.add(video.path, video.name, demo_videos.rules_for(video.key), video.repeat)
            items[scene]["key"] = video.key
        else:  # the same file again: play the one already there
            video.path.unlink(missing_ok=True)
        op.engine.jump(scene)
        return {"scene": scene, "name": video.name, "seconds": video.seconds}

    @app.put("/api/demo/zone")
    def draw_zone(body: Area) -> dict[str, Any]:
        """Demo mode only: mark an area of the video on screen (none: back to the video's own settings), and play it again."""
        source = None if op.engine is None else op.engine.source
        if source is None or not getattr(source, "stay", False) or source.playing is None:
            raise HTTPException(409, "Zones can only be drawn here in the demo.")
        item = source.items[source.playing]
        own = item.setdefault("own_rules", item["camera_rules"])
        try:
            rules = own if body.polygon is None else demo_videos.with_zone(own, body.polygon)
        except (ValueError, TypeError) as err:
            raise HTTPException(422, str(err))
        item["camera_rules"], item["drawn"] = rules, body.polygon is not None
        if item.get("key"):
            demo_videos.remember(item["key"], rules)
        op.engine.jump(source.playing)
        return {"zones": len(rules.zones)}

    @app.get("/api/performance")
    def performance() -> dict[str, Any]:
        return dict(data.performance(op.model_name, op.thresholds, off=("Suspicious activity",) if op.suspicious() == "off" else ()), functions=data.function_status())

    @app.get("/api/system")
    def system() -> dict[str, Any]:
        return op.system()

    @app.post("/api/recordings")
    def upload(file: UploadFile = File(...)) -> dict[str, Any]:
        try:
            return op.jobs.start(file.filename or "video", file.file, op.camera_busy()).view()
        except Refused as exc:
            raise HTTPException(409, str(exc))

    @app.get("/api/recordings")
    def recordings() -> dict[str, Any]:
        return {"camera_busy": op.camera_busy(), "jobs": [j.view() for j in reversed(list(op.jobs.jobs.values()))]}

    @app.get("/api/recordings/{job_id}")
    def recording(job_id: str) -> dict[str, Any]:
        job = op.jobs.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "That review is no longer available.")
        return job.view() | {"result": op.jobs.result(job_id)}

    @app.post("/api/recordings/{job_id}/cancel")
    def cancel(job_id: str) -> dict[str, Any]:
        if not op.jobs.cancel(job_id):
            raise HTTPException(409, "That review is not running.")
        return op.jobs.jobs[job_id].view()

    @app.get("/api/recordings/{job_id}/file/{name}")
    def recording_file(job_id: str, name: str) -> FileResponse:
        path = op.jobs.file(job_id, name)
        if path is None:
            raise HTTPException(404, "That file is not available.")
        return FileResponse(path)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app

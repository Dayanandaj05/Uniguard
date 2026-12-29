"""A stand-in camera engine so the operator screens can be tested in every state without models.

Test code only: nothing here is shipped or shown as a result.
"""
from __future__ import annotations

import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn

from src.live.config import load_live_config
from src.live.store import IncidentStore
from src.web.jobs import ReviewJobs
from src.web.server import Operator, create_app

from src.rules.engine import BehaviourRules
from src.rules.zones import CameraRules

THRESHOLDS = {"violence_potential": 0.49, "violence_critical": 0.946, "fall": 0.65, "suspicious": 0.965}
STUB = """
import json, sys, time
from pathlib import Path
video, out = Path(sys.argv[1]), Path(sys.argv[2])
if video.stat().st_size < 100:
    sys.exit("error: this file is not a video")
for stage in ("tracking", "models_loaded", "scoring", "annotated_video", "evidence"):
    time.sleep(float(sys.argv[3]))
    print("STAGE done", stage, flush=True)
(out / "alerts.json").write_text(json.dumps({"fps": 25.0, "num_frames": 250, "windows": [], "alerts": [
    {"module": "Violence", "level": "Critical", "category": "violence", "timestamp": "video+5.00s",
     "rule_fired": "violence score 0.97"}]}))
"""


class StubJobs(ReviewJobs):
    step_s = 0.3

    def command(self, video: Path, out: Path) -> list[str]:
        return [sys.executable, "-c", STUB, str(video), str(out), str(self.step_s)]

    def scene_command(self, video: Path, out: Path) -> None:
        return None


@dataclass
class Open:
    level: str
    people: list[str]


class Incidents:
    def __init__(self) -> None:
        self.open: dict[str, Open] = {}


class FakeEngine:
    def __init__(self, store: IncidentStore) -> None:
        self.store = store
        self.state, self.level, self.current = "LIVE", "Normal", None
        self.latest = (0.0, np.full((720, 1280, 3), 90, np.uint8))
        self.latest_people: dict = {}
        self.live_heat = None
        self.incidents = Incidents()
        self.rules = BehaviourRules(CameraRules())
        self.history: deque = deque(maxlen=121)
        self.timings = {k: deque() for k in ("track", "violence", "suspicious", "delay", "explain")}

    def set_rules(self, rules: CameraRules) -> None:
        self.rules = BehaviourRules(rules)

    def camera_state(self) -> str:
        return self.state

    def status(self) -> dict[str, Any]:
        live = self.state in ("LIVE", "ENDED", "DELAYED")
        return {"state": self.state, "level": self.level if live else None, "camera": "Camera 1",
                "source": "file:test.mp4", "decision": None, "delay_s": 0.4 if live else None,
                "decision_age_s": None, "current_incident": self.current,
                "open_incidents": [] if self.current is None else [self.current], "uptime_s": 100.0,
                "counts": {"frames": 10, "windows": 2}, "dropped": {"tracking": 0}, "queues": {},
                "workers": {"capture": {"alive": True, "restarts": 0, "last_error": None}}}


class Served:
    """The app on a free local port, with a fake camera (or none)."""

    def __init__(self, folder: Path, camera: bool = True, port: int | None = None) -> None:
        cfg = load_live_config(None)
        cfg["storage"]["folder"] = str(folder)
        cfg["camera"]["rules"] = str(Path(folder) / "camera.json")  # never the real settings
        self.store = IncidentStore(folder)
        self.engine = FakeEngine(self.store) if camera else None
        self.jobs = StubJobs(Path(folder) / "recordings", "configs/demo_new.yaml")
        self.operator = Operator(self.engine, self.store, self.jobs, cfg, THRESHOLDS, "demo-new",
                                 "VideoMAE-Base (fine-tuned)")
        self.app = create_app(self.operator)
        if port is None:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
        self.port, self.url = port, f"http://127.0.0.1:{port}"
        self.server: uvicorn.Server | None = None

    def start(self) -> "Served":
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port,
                                                    log_level="error", timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(10)

    def add_incident(self, module: str = "Violence", level: str = "Critical", category: str = "violence",
                     **more: Any) -> int:
        values = {"camera": "Camera 1", "module": module, "level": level, "category": category,
                  "started": "2026-12-24T10:15:02", "ended": "2026-12-24T10:15:09", "peak_score": 0.97,
                  "threshold": 0.946, "person": "27,30", "attribution": "heuristic attribution",
                  "reason": "violence score 0.97 (VideoMAE-Base (fine-tuned))", "evidence": {},
                  "model_version": "demo-new", "status": "open"}
        if module == "Violence":  # what the hiding test found
            values["who"] = {"named": ["27", "30"], "score": 0.97, "hidden_score": 0.2, "elsewhere_score": 0.96,
                             "people_tested": ["27", "30", "31"]}
        return self.store.add(**(values | more))

    def show(self, state: str = "LIVE", level: str = "Normal", incident: int | None = None) -> None:
        self.engine.state, self.engine.level, self.engine.current = state, level, incident

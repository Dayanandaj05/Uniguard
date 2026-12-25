"""Overnight stability test: the whole live system for hours, with staged events and injected faults.

Normal surveillance footage (MEVA) is played again and again as a camera. Every few minutes a staged event clip
is played in its place, at a recorded time. Faults are injected on a schedule: camera lost, picture frozen, a
worker crash, and a storage limit that is nearly full. A browser-like client watches the status socket and the
video stream. One line of measurements is written every minute.

    scripts/soak.sh --hours 6                      # run (writes under cache/soak/<time>/ and the report)
    python scripts/soak.py --report cache/soak/<time>   # rebuild the report of a run that was cut off
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.live.sources import Source

SIZE = (1280, 720)  # a camera does not change resolution, so every clip is fitted to this
# Staged clips and the module that should answer. None is from a test set (demo/CLIPS.md). Several were training or
# validation data, so catching them shows that the system keeps working, not how accurate it is.
EVENTS = [("demo/clips/2_fall_in_a_coffee_room.mp4", "Distress"),
          ("demo/clips/1_violence_in_a_cafe.avi", "Violence"),
          ("demo/clips/3_suspicious_activity_in_a_shop.mp4", "Suspicious activity")]
FAULTS = ("camera_lost", "frozen", "worker_crash", "storage_full")
FAULT_SECONDS = {"camera_lost": 60, "frozen": 30, "worker_crash": 0, "storage_full": 300}


def fit(frame: np.ndarray) -> np.ndarray:
    """Letterbox to the camera's size."""
    w, h = SIZE
    scale = min(w / frame.shape[1], h / frame.shape[0])
    small = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
    out = np.zeros((h, w, 3), np.uint8)
    top, left = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[top:top + small.shape[0], left:left + small.shape[1]] = small
    return out


class SoakCamera(Source):
    """Normal videos in a loop, an event clip every `every_s`, delivered in real time. Can be broken on purpose."""

    def __init__(self, normal: list[Path], every_s: float, log: Path) -> None:
        super().__init__("soak test camera")
        self.normal, self.every_s, self.log = normal, every_s, log
        self.cap: cv2.VideoCapture | None = None
        self.started: float | None = None
        self.ts = 0.0
        self.next_event = every_s
        self.event: dict[str, Any] | None = None
        self.events_done = 0
        self.index = -1  # position in the normal playlist; it goes past len(normal) on later passes
        self.saved: cv2.VideoCapture | None = None  # the normal video waiting while an event plays
        self.lost_until = self.frozen_until = 0.0
        self.last: np.ndarray | None = None

    def open(self) -> bool:
        if time.monotonic() < self.lost_until:
            return False
        if self.cap is None:
            self.cap = self._next_normal()
        return True

    def _next_normal(self) -> cv2.VideoCapture:
        self.index += 1
        if self.index % len(self.normal) == 0:
            self.note({"kind": "pass", "n": self.index // len(self.normal) + 1, "stream_s": self.ts})
        return cv2.VideoCapture(str(self.normal[self.index % len(self.normal)]))

    def note(self, record: dict[str, Any]) -> None:
        with self.log.open("a") as fh:
            fh.write(json.dumps(record) + "\n")

    def read(self) -> "tuple[np.ndarray, float] | None":
        now = time.monotonic()
        if now < self.lost_until or self.cap is None:
            return None
        if self.started is None:
            self.started = now
        if now < self.frozen_until and self.last is not None:
            frame, fps = self.last.copy(), 30.0
        else:
            if self.event is None and self.ts >= self.next_event:
                path, module = EVENTS[self.events_done % len(EVENTS)]
                self.saved, self.cap = self.cap, cv2.VideoCapture(str(ROOT / path))
                self.event = {"kind": "event", "clip": Path(path).name, "module": module, "start_s": self.ts}
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            ok, frame = self.cap.read()
            if not ok:
                self.cap.release()
                if self.event is not None:
                    self.note(self.event | {"end_s": self.ts})
                    self.event, self.cap, self.saved = None, self.saved, None
                    self.events_done += 1
                    self.next_event += self.every_s
                else:
                    self.cap = self._next_normal()
                ok, frame = self.cap.read()
                if not ok:
                    return None
            frame = fit(frame)
            self.last = frame
        self.ts += 1.0 / fps
        behind = now - self.started - self.ts
        if behind > 1.0:  # after an outage the picture is live again: time jumps, as a camera's would
            self.ts += behind
        elif behind < 0:
            time.sleep(-behind)
        return frame, self.ts

    def close(self) -> None:
        pass  # reconnecting must not restart the playlist


def battery() -> str:
    try:
        lines = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout.splitlines()
        return f"{'AC' if 'AC Power' in lines[0] else 'battery'} {lines[1].split(chr(9))[1].split(';')[0]}"
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return "unknown"


def watch(url: str, stop: threading.Event, seen: dict[str, int]) -> None:
    """An operator's browser: the status socket and the video stream, reconnecting when they drop."""
    import httpx
    from websockets.sync.client import connect

    def status() -> None:
        while not stop.is_set():
            try:
                with connect(url.replace("http", "ws") + "/ws", open_timeout=10, max_size=None) as ws:
                    while not stop.is_set():
                        ws.recv(timeout=10)
                        seen["status"] += 1
            except Exception:  # the client of a test: count it and come back
                seen["status_errors"] += 1
                stop.wait(2)

    def video() -> None:
        while not stop.is_set():
            try:
                with httpx.stream("GET", url + "/video.mjpg?skeleton=1&blur=1", timeout=10) as r:
                    for chunk in r.iter_bytes():
                        seen["video_bytes"] += len(chunk)
                        if stop.is_set():
                            break
                stop.wait(2)
            except Exception:
                seen["video_errors"] += 1
                stop.wait(2)

    for target in (status, video):
        threading.Thread(target=target, daemon=True).start()


def run(a: argparse.Namespace) -> Path:
    import psutil
    import torch
    import uvicorn

    from src.live.config import load_live_config
    from src.live.engine import Engine
    from src.live.models import LiveModels
    from src.live.store import IncidentStore
    from src.web.jobs import ReviewJobs
    from src.web.server import Operator, create_app

    out = ROOT / "cache" / "soak" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    cfg = load_live_config(None)
    cfg["storage"]["folder"] = str(out / "store")
    models = LiveModels(cfg["models"])
    tracker = models.new_tracker()
    models.warm_up(tracker)
    store = IncidentStore(cfg["storage"]["folder"])
    camera = SoakCamera(sorted(Path(a.normal).glob("*.avi")), a.event_minutes * 60, out / "schedule.jsonl")
    engine = Engine(camera, cfg, models, store, tracker)
    jobs = ReviewJobs(out / "recordings", cfg["models"])
    app = create_app(Operator(engine, store, jobs, cfg, models.thresholds, models.version, models.violence_name))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="error",
                                           timeout_graceful_shutdown=2))
    threading.Thread(target=server.run, daemon=True).start()

    crash = threading.Event()
    violence = models.violence

    def failing_violence(frames):
        if crash.is_set():
            crash.clear()
            raise RuntimeError("soak test: injected scoring crash")
        return violence(frames)

    models.violence = failing_violence
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    seen = {"status": 0, "status_errors": 0, "video_bytes": 0, "video_errors": 0}
    engine.start()
    watch(f"http://127.0.0.1:{a.port}", stop, seen)
    process = psutil.Process()
    began = time.monotonic()
    next_minute, next_fault, faults = began + 60, began + a.fault_minutes * 60 / 2, 0
    recovering: dict[str, Any] | None = None
    limit = cfg["storage"]["max_total_mb"]
    restore_at = None
    last = dict(engine.counts)
    print(f"soak test: {a.hours} h, results in {out.relative_to(ROOT)}", flush=True)
    while not stop.wait(0.5) and time.monotonic() - began < a.hours * 3600:
        now = time.monotonic()
        if restore_at is not None and now >= restore_at:
            cfg["storage"]["max_total_mb"], restore_at = limit, None
        if now >= next_fault and recovering is None and camera.event is None:
            kind = FAULTS[faults % len(FAULTS)]
            faults += 1
            next_fault = now + a.fault_minutes * 60
            seconds = FAULT_SECONDS[kind]
            record = {"kind": "fault", "fault": kind, "stream_s": camera.ts, "seconds": seconds,
                      "restarts_before": sum(w.restarts for w in engine.workers)}
            if kind == "camera_lost":
                camera.lost_until = now + seconds
            elif kind == "frozen":
                camera.frozen_until = now + seconds
            elif kind == "worker_crash":
                crash.set()
            else:  # room for about one more alert: old evidence has to be thrown away
                record["used_mb_before"] = round(store.used_mb(), 1)
                cfg["storage"]["max_total_mb"], restore_at = max(store.used_mb() * 0.5, 3.0), now + seconds
            recovering = record | {"over_at": now + seconds, "began": now,
                                   "windows": engine.counts["windows"], "states": []}
        if recovering is not None:
            if recovering["fault"] == "storage_full" and now < recovering["over_at"]:
                recovering["used_mb_lowest"] = min(recovering.get("used_mb_lowest", 1e9), round(store.used_mb(), 1))
            state = engine.camera_state()
            if state not in recovering["states"]:
                recovering["states"].append(state)
            fresh = now > recovering["over_at"] and engine.counts["windows"] > recovering["windows"] + (
                1 if recovering["fault"] != "worker_crash" else 0)
            if (fresh and state == "LIVE") or now - recovering["over_at"] > 180:
                done = {k: v for k, v in recovering.items() if k not in ("over_at", "began", "windows")}
                done |= {"recovered": bool(fresh and state == "LIVE"),
                         "recovery_s": round(now - recovering["over_at"], 1),
                         "restarts": sum(w.restarts for w in engine.workers) - recovering["restarts_before"]}
                if done["fault"] == "storage_full":
                    done["used_mb_after"] = round(store.used_mb(), 1)
                camera.note(done)
                recovering = None
        if now >= next_minute:
            next_minute += 60
            delays = [d["delay_s"] for d in list(engine.decisions) if now - d["wall"] <= 60]
            track = list(engine.timings["track"])[-600:]
            counts = dict(engine.counts)
            row = {"minute": round((now - began) / 60), "state": engine.camera_state(),
                   "frames": counts["frames"] - last["frames"], "tracked": counts["tracked"] - last["tracked"],
                   "windows": counts["windows"] - last["windows"],
                   "delay_median_s": round(statistics.median(delays), 3) if delays else None,
                   "delay_max_s": round(max(delays), 3) if delays else None,
                   "track_median_s": round(statistics.median(track), 4) if track else None,
                   "dropped": engine.status()["dropped"], "queues": engine.status()["queues"],
                   "restarts": sum(w.restarts for w in engine.workers),
                   "alive": sum(w.is_alive() for w in engine.workers),
                   "rss_mb": round(process.memory_info().rss / 1e6),
                   "mps_mb": round(torch.mps.driver_allocated_memory() / 1e6) if torch.backends.mps.is_available() else 0,
                   "threads": process.num_threads(), "disk_mb": round(store.used_mb(), 1),
                   "client": dict(seen), "power": battery()}
            last = counts
            with (out / "minutes.jsonl").open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    stop.set()
    server.should_exit = True
    clean = engine.stop(timeout=30)
    camera.note({"kind": "end", "stream_s": camera.ts, "clean_stop": clean,
                 "hours": round((time.monotonic() - began) / 3600, 3)})
    return out


def report(folder: Path) -> dict[str, Any]:
    """Everything the run is judged on, from its logs and its incident database."""
    from src.live.store import IncidentStore

    minutes = [json.loads(x) for x in (folder / "minutes.jsonl").read_text().splitlines()]
    notes = [json.loads(x) for x in (folder / "schedule.jsonl").read_text().splitlines()]
    events = [n for n in notes if n["kind"] == "event"]
    faults = [n for n in notes if n["kind"] == "fault"]
    end = next((n for n in notes if n["kind"] == "end"), None)
    rows = IncidentStore(folder / "store").recent(100000)
    last_s = end["stream_s"] if end else max((r["stream_end"] or 0 for r in rows), default=0)
    passes = [n for n in notes if n["kind"] == "pass"]
    unique_s = passes[1]["stream_s"] if len(passes) > 1 else last_s  # the first time through the normal footage

    def overlaps(r: dict, a: float, b: float) -> bool:
        return r["stream_start"] <= b and (r["stream_end"] or r["stream_start"]) >= a

    caught = [e | {"caught": any(r["module"] == e["module"] and overlaps(r, e["start_s"], e["end_s"] + 5)
                                 for r in rows)} for e in events]
    staged = [(e["start_s"] - 5, e["end_s"] + 10) for e in events]
    staged += [(f["stream_s"], f["stream_s"] + f["seconds"] + 10) for f in faults if f["fault"] in ("camera_lost", "frozen")]
    false = [r for r in rows if not any(overlaps(r, a, b) for a, b in staged)]
    normal_s = unique_s - sum(max(0.0, min(b, unique_s) - a) for a, b in staged if a < unique_s)
    by_category: dict[str, int] = {}
    for r in false:
        if r["stream_start"] < unique_s:
            key = f"{r['module']} ({r['level']})"
            by_category[key] = by_category.get(key, 0) + 1
    fifth = max(len(minutes) // 5, 1)

    def edge(key: str, part: list) -> float | None:
        values = [m[key] for m in part if m[key] is not None]
        return round(statistics.median(values), 4) if values else None

    hours = np.array([m["minute"] / 60 for m in minutes])
    rss = np.array([m["rss_mb"] for m in minutes])
    settled = hours >= min(0.25, hours[-1] / 2)  # the first minutes load caches
    slope = float(np.polyfit(hours[settled], rss[settled], 1)[0]) if settled.sum() > 2 else None
    return {"data_source": "soak test: MEVA normal footage looped, staged demo clips, injected faults",
            "folder": str(folder.relative_to(ROOT)), "hours": end["hours"] if end else round(minutes[-1]["minute"] / 60, 3),
            "ended_cleanly": bool(end and end["clean_stop"]),
            "power": sorted({m["power"].split()[0] for m in minutes}),
            "unique_normal_hours": round(normal_s / 3600, 3),
            "false_incidents_on_unique_normal_footage": {
                k: {"count": v, "per_hour": round(v / (normal_s / 3600), 2)} for k, v in sorted(by_category.items())},
            "false_incidents_all_passes": len(false),
            "events": {m: {"inserted": sum(e["module"] == m for e in caught),
                           "caught": sum(e["module"] == m and e["caught"] for e in caught)} for _, m in EVENTS},
            "faults": faults,
            "memory_mb": {"first_fifth": edge("rss_mb", minutes[:fifth]), "last_fifth": edge("rss_mb", minutes[-fifth:]),
                          "max": int(rss.max()), "slope_per_hour": None if slope is None else round(slope, 1),
                          "mps_first_fifth": edge("mps_mb", minutes[:fifth]), "mps_last_fifth": edge("mps_mb", minutes[-fifth:])},
            "speed": {k: {"first_fifth": edge(k, minutes[:fifth]), "last_fifth": edge(k, minutes[-fifth:])}
                      for k in ("delay_median_s", "track_median_s", "tracked")},
            "worker_restarts": minutes[-1]["restarts"], "workers_alive_at_end": minutes[-1]["alive"],
            "disk_mb_max": max(m["disk_mb"] for m in minutes), "client": minutes[-1]["client"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--normal", default="cache/normal/meva")
    ap.add_argument("--event-minutes", type=float, default=5.0)
    ap.add_argument("--fault-minutes", type=float, default=30.0)
    ap.add_argument("--port", type=int, default=8713)
    ap.add_argument("--out", help="report file (default docs/build/soak_<hours>h.json)")
    ap.add_argument("--report", type=Path, help="only rebuild the report of this run folder")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    folder = a.report.resolve() if a.report else run(a)
    result = report(folder)
    target = Path(a.out or f"docs/build/soak_{result['hours']:.0f}h.json")
    target.parent.mkdir(parents=True, exist_ok=True)  # a long run must not be lost to a missing folder
    target.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print("ALL DONE")


if __name__ == "__main__":
    main()

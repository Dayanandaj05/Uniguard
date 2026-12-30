"""The live engine: capture, tracking, scoring, explanation and evidence, each in its own thread.

    capture ─┬─> tracking queue ──> tracker ──> track log ─┐
             ├─> frame buffer ──> (every 2.5 s) window queue ──> scorer ──> WindowDecider ──> incidents
             └─> JPEG buffer ─────────────────────────────────────> explain queue ──> evidence queue ──> files

Every queue is short and drops its oldest item, so a slow stage skips frames instead of falling behind.
Scores and alert decisions are the file pipeline's (`src/app/pipeline.WindowDecider`).
"""
from __future__ import annotations

import hashlib
import datetime as dt
import logging
import threading
import time
from pathlib import Path
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

import cv2
import numpy as np

from src.live import presets
from src.app.pipeline import WindowDecider
from src.app.signs import LIVE_HOLDS
from src.common.paths import redact_paths
from src.live.buffers import DropQueue, TimedRing
from src.live.evidence import Heat, person_heat, write_evidence
from src.live.health import PictureHealth
from src.live.incidents import SIGN, Change, IncidentManager, module_name
from src.person.signs import for_camera
from src.rules.engine import BehaviourRules
from src.rules.zones import CameraRules, load as load_rules
from src.live.notify import Notifier
from src.live.sources import CaptureSource, Source
from src.live.store import IncidentStore
from src.xai.occlusion import blame
from src.live.tracklog import Tracked, on_every_frame, step_tracker, window_tracks
from src.live.windows import WindowClock
from src.live.worker import Worker

log = logging.getLogger("uniguard.live")


@dataclass
class Job:
    """One complete window, holding its own frames so the buffer can move on."""

    start: float
    end: float
    frames: list[tuple[float, np.ndarray]]
    ready: float  # wall clock when the last frame of the window had arrived
    generation: int = 0  # which unbroken stretch of the input it belongs to
    final: bool = False  # last window of a file


@dataclass
class Pending:
    """An alert on its way to becoming evidence files."""

    incident: int
    alert: dict[str, Any]
    job: Job
    times: list[float]  # stream times of the window's frames, for the per-person heatmaps
    heat: Heat | None = None
    queued: float = field(default_factory=time.monotonic)


class Engine:
    """Runs one camera. `start()`, then read `status()`; `stop()` shuts every thread down."""

    def __init__(self, source: Source, cfg: Mapping[str, Any], models: Any, store: IncidentStore,
                 tracker: Any = None) -> None:
        self.source, self.cfg, self.models, self.store = source, cfg, models, store
        self.health_cfg, self.ev = cfg["health"], cfg["evidence"]
        self.size = float(cfg["windows"]["seconds"])
        self.stride = float(cfg["windows"]["stride_seconds"])
        queues = cfg["queues"]
        self.to_track: DropQueue = DropQueue(queues["tracking"])
        self.to_score: DropQueue = DropQueue(queues["windows"])
        self.to_explain: DropQueue = DropQueue(queues["explain"])
        self.to_save: DropQueue = DropQueue(queues["evidence"])
        keep = self.ev["before_s"] + self.ev["after_s"] + 30.0
        self.frames = TimedRing(self.size + 0.5)
        self.jpegs = TimedRing(keep)
        self.records = TimedRing(keep)
        self.clock = WindowClock(float(cfg["windows"]["seconds"]), float(cfg["windows"]["stride_seconds"]),
                                 tuple(float(v) for v in cfg["windows"].get("opening_seconds", ())))
        self._full_windows: dict[int, int] = {}  # per stretch of video, how many whole windows were judged
        self.picture = PictureHealth(self.health_cfg)
        self.tracker = tracker
        self.decider = self._new_decider()
        path = cfg["camera"].get("rules")  # zones and object rules of this camera; none drawn: no rule runs
        self.rules_path = None if path is None else Path(path)
        self.rules = BehaviourRules(CameraRules() if self.rules_path is None else load_rules(self.rules_path))
        if getattr(models, "thresholds", None) is not None:
            presets.apply(models, self.decider, self.rules.rules.sensitivity)
        self.signs = for_camera(self.rules.rules)  # distress signs other than falls, for each person
        self.rule_events: deque = deque(maxlen=50)  # found while tracking, reported with the next window
        self.incidents = IncidentManager(cfg["incidents"]["close_after_s"], tuple(cfg["incidents"]["watch_modules"]))
        self.notifier = Notifier(cfg["telegram"])
        self.to_notify: DropQueue = DropQueue(20)
        self.history: deque[dict[str, Any]] = deque(maxlen=int(300 / float(cfg["windows"]["stride_seconds"])) + 1)
        self.stopping = threading.Event()
        self.decisions: deque[dict[str, Any]] = deque(maxlen=200)  # one per scored window, newest last
        self.timings: dict[str, deque[float]] = {k: deque(maxlen=2000) for k in
                                                ("track", "signs", "violence", "suspicious", "delay", "explain", "evidence")}
        self.counts = {"frames": 0, "tracked": 0, "windows": 0, "skipped_windows": 0, "reconnects": 0, "alerts": 0}
        self.latest: tuple[float, np.ndarray] | None = None
        self.latest_people: dict[str, tuple[list[float], np.ndarray]] = {}
        self.latest_marks: dict[str, list[int]] = {}  # body points behind a distress sign, per person
        self.live_heat: tuple[float, np.ndarray] | None = None  # (window end, map) of the last violence alert
        self.input_ended = False
        self.generation = 0  # raised after a gap in the input; the tracker then starts afresh
        self._tracker_generation = 0
        self._scored_generation = 0  # stretch of the window being scored
        self._decided_generation = 0  # and of the newest finished decision
        self._skip_before = 0  # demo mode: windows of older stretches than this are not scored
        self._since = 0  # demo mode: incidents up to this number belong to an earlier choice
        self.alert_after: dict[int, float] = {}  # demo mode: seconds of video between the start of a scene and its alert
        self._clear_log = False  # demo mode: empty the incident log when the next scene is scored
        self._scene_rules = -1  # generation whose demo-scene settings are in force
        self._processed_ts = -1.0
        self._next_jpeg = 0.0
        self._busy: set[str] = set()
        self._pending: list[Pending] = []  # every alert whose evidence is not saved yet
        self._waiting: list[Pending] = []  # explained, waiting for the video after the alert
        self._started = time.monotonic()
        self._first_frame: float | None = None
        self._last_frame: float | None = None
        self._last_ts: float | None = None
        self._source_open = False
        self._failures = 0
        self._origin: float | None = None  # camera clock value that counts as stream time 0
        self.workers = [
            Worker("capture", self._capture, self.stopping, self._reopen),
            Worker("tracking", self._track, self.stopping, self._new_tracker),
            Worker("scoring", self._score, self.stopping),
            Worker("explain", self._explain, self.stopping),
            Worker("evidence", self._save, self.stopping),
            Worker("notify", self._notify, self.stopping),
        ]

    # ---- life cycle -------------------------------------------------------
    def _new_decider(self) -> WindowDecider:
        # raised hands and covered faces are followed over time by self.signs; lying down stays part of the fall module
        return WindowDecider(alert_cfg=self.models.alert_cfg, fall_model=self.models.fall_model,
                             holds=LIVE_HOLDS)

    def start(self) -> None:
        if self.tracker is None:
            self.tracker = self.models.new_tracker()
        self._started = time.monotonic()
        for w in self.workers:
            w.start()

    def stop(self, timeout: float = 15.0) -> bool:
        """Stop every thread; True if they all ended in time."""
        self.stopping.set()
        deadline = time.monotonic() + timeout
        for w in self.workers:
            if w.is_alive():
                w.join(max(0.0, deadline - time.monotonic()))
        clean = not any(w.is_alive() for w in self.workers)
        if not self.workers[0].is_alive():
            self.source.close()
        if clean:
            for change in self.incidents.close_all():
                self.store.update(change.incident.row, status="closed")
            self._flush()
        return clean

    def _flush(self) -> None:
        """Save what is left of the evidence for alerts that were still waiting when the engine stopped."""
        for p in list(self._pending):
            p.alert.pop("heat", None)
            try:
                self._write(p)
            except Exception:  # shutting down: one bad clip must not lose the others
                log.exception("could not save the evidence of incident %s", p.incident)
            self._pending.remove(p)
        self._waiting.clear()

    def finished(self) -> bool:
        """A file has been read and everything it raised is scored and saved."""
        return (self.input_ended and not self._busy and not self._pending and not len(self.to_track)
                and not len(self.to_score) and not len(self.to_explain) and not len(self.to_save))

    def wait_finished(self, timeout: float = 600.0) -> bool:
        deadline = time.monotonic() + timeout
        quiet = 0
        while time.monotonic() < deadline:
            quiet = quiet + 1 if self.finished() else 0
            if quiet >= 3:  # an item can be between two queues for a moment
                return True
            time.sleep(0.1)
        return False

    # ---- demo mode --------------------------------------------------------
    def jump(self, scene: int, reset: bool = False) -> None:
        """Demo mode: start a scene now. With `reset` the incident list and the score chart are emptied too."""
        if not hasattr(self.source, "jump"):
            raise ValueError("Only demo mode has scenes.")
        before, self._skip_before = self._skip_before, self.generation + 1  # nothing more is decided about the scene that is cut off
        try:  # set before the jump: the capture thread may begin the new scene at once
            self.source.jump(scene)
        except ValueError:
            self._skip_before = before
            raise
        self._since = max((r["id"] for r in self.store.recent(1)), default=self._since)
        if reset:
            self._clear_log = True  # once more when the new scene is scored: a window may be in work right now
            self.history.clear()
            self.store.clear()

    def detected(self) -> list[dict[str, Any]]:
        """Demo mode: what has been raised since the scene on screen was chosen, oldest first."""
        if not getattr(self.source, "stay", False):
            return []
        rows = [r for r in self.store.recent(30) if r["id"] > self._since and r["level"] != "Watch"]
        return [dict(r, after_s=self.alert_after.get(r["id"])) for r in reversed(rows)]

    # ---- capture ----------------------------------------------------------
    def _reopen(self) -> None:
        self.source.close()
        self._source_open = False

    def _wait_to_reconnect(self) -> None:
        self._source_open = False
        self.source.close()
        wait = min(self.health_cfg["reconnect_first_s"] * 2 ** self._failures, self.health_cfg["reconnect_max_s"])
        self._failures += 1
        self.counts["reconnects"] += 1
        log.warning("%s: no frame; trying again in %.0f s", self.source.label, wait)
        self.stopping.wait(wait)

    def _capture(self) -> None:
        if self.input_ended:
            self.stopping.wait(0.2)
            return
        if not self._source_open:
            if not self.source.open():
                self._wait_to_reconnect()
                return
            self._source_open = True
        got = self.source.read()
        if got is None:
            if self.source.finite:
                self._end_of_input()
            else:
                self._wait_to_reconnect()
            return
        self._failures = 0
        frame, ts = got
        now = time.monotonic()
        if isinstance(self.source, CaptureSource):
            self._origin = ts if self._origin is None else self._origin
            ts -= self._origin
        width = self.cfg["camera"]["max_width"]
        if frame.shape[1] > width:
            frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
        if self._last_ts is not None and ts - self._last_ts > self.stride:
            self._after_gap(self._end_of_clip(now))
        self._first_frame = now if self._first_frame is None else self._first_frame
        self._last_frame, self._last_ts = now, ts
        self.counts["frames"] += 1
        self.latest = (ts, frame)
        problem = self.picture.update(frame, ts)
        self.frames.add(ts, frame)
        self.to_track.put((ts, frame))
        self._keep_jpeg(ts, frame)
        for start, end in self.clock.push(ts):
            if problem is None:
                self.to_score.put(Job(start, end, self.frames.between(start, end), now, generation=self.generation))
            else:
                self.counts["skipped_windows"] += 1

    def _keep_jpeg(self, ts: float, frame: np.ndarray) -> None:
        step = 1.0 / self.ev["fps"]
        if ts < self._next_jpeg - 1e-6:
            return
        # keep the average rate at `fps` whatever the camera's rate; after a gap, start again from here
        self._next_jpeg = self._next_jpeg + step if ts - self._next_jpeg < step else ts + step
        width = self.ev["width"]
        if frame.shape[1] > width:
            frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.ev["jpeg_quality"]])
        if ok:
            self.jpegs.add(ts, jpg.tobytes())

    def _end_of_clip(self, now: float) -> bool:
        """Demo: the next recorded video has begun, so judge the end of the one that finished. A real camera
        that stopped has no end worth judging, and a video cut off by another choice is not judged."""
        if not hasattr(self.source, "begun") or self.clock.last_end is None:
            return False
        duration = self._last_ts + 1.0 / getattr(self.source, "fps", 30.0)
        if duration - self.clock.last_end < 1.0:  # almost the window just judged: it must not count twice
            return False
        for start, end in self.clock.finish(duration):
            self.to_score.put(Job(start, end, self.frames.between(start, end), now, generation=self.generation))
        return True

    def _after_gap(self, end_queued: bool = False) -> None:
        """The picture stopped for longer than a stride: nothing from before belongs to what comes next."""
        self.clock.reset()
        self.picture.reset()
        self.frames.clear()
        self.to_track.clear()
        self.generation += 1
        self.latest_people, self.latest_marks = {}, {}
        if not end_queued:  # otherwise the end of the video still needs what came before it
            self.decider.scene.reset()
            self.decider.distress.reset()

    def _end_of_input(self) -> None:
        duration = (self._last_ts or 0.0) + 1.0 / getattr(self.source, "fps", 30.0)
        for start, end in self.clock.finish(duration) if self._last_ts is not None else []:
            self.to_score.put(Job(start, end, self.frames.between(start, end), time.monotonic(), True,
                                  self.generation))
        self.input_ended = True

    # ---- tracking ---------------------------------------------------------
    def _stretch(self, ts: float) -> float:
        """Which unbroken stretch the picture at `ts` belongs to. In demo mode it comes from the time of the picture itself: a last
        picture of the old scene, still being tracked during a switch, must not pass its zone or its people to the new one."""
        return self.source.begun(ts) if hasattr(self.source, "begun") else self.generation

    def _new_tracker(self) -> None:
        self.tracker = self.models.new_tracker()

    def _track(self) -> None:
        self._busy.discard("tracking")
        item = self.to_track.get()
        if item is None:
            return
        self._busy.add("tracking")
        ts, frame = item
        stretch = self._stretch(ts)
        if self._tracker_generation != stretch:
            self._tracker_generation = stretch
            self._new_tracker()
            self.signs = for_camera(self.rules.rules)
        if hasattr(self.source, "rules_at") and self._scene_rules != stretch:  # demo mode: a new scene
            self._scene_rules = stretch
            self.set_rules(self.source.rules_at(ts))
        began = time.perf_counter()
        with self.models.gpu:
            people, confirmed = step_tracker(self.tracker, frame, self.models.detect(frame))
        self.timings["track"].append(time.perf_counter() - began)
        self.records.add(ts, Tracked(ts, frame.shape[:2], people, confirmed))
        self.latest_people = {t: v for t, v in people.items() if t in confirmed}
        began = time.perf_counter()
        self.signs.step(ts, {t: v for t, v in people.items() if t in confirmed}, frame.shape[:2], frame)
        # the body points behind each sign that has reached its time, for the picture (read by the web thread)
        self.latest_marks = {r["person"]: r["joints"] for r in self.signs.report()}
        self.timings["signs"].append(time.perf_counter() - began)
        if self.rules.active:
            boxes = {t: v[0] for t, v in people.items() if t in confirmed}
            self.rule_events.extend(self.rules.step(ts, frame, boxes, dt.datetime.now()))
        self._processed_ts = ts
        self.counts["tracked"] += 1
        self._busy.discard("tracking")

    # ---- scoring ----------------------------------------------------------
    def _score(self) -> None:
        self._busy.discard("scoring")
        job = self.to_score.get()
        if job is None:
            return
        if job.generation < self._skip_before:
            return
        self._busy.add("scoring")
        if job.generation != self._scored_generation:
            self._scored_generation = job.generation
            if hasattr(self.source, "rules_at"):  # demo mode: the incidents of the last scene are over
                for change in self.incidents.close_all():
                    self.store.update(change.incident.row, status="closed")
                self.decider.scene.reset()  # a late window of the last scene must not count for this one
                self.decider.distress.reset()
                if self._clear_log:
                    self._clear_log = False
                    self.store.clear()
        if len(job.frames) < self.cfg["windows"]["min_frames"]:
            self.counts["skipped_windows"] += 1
            return
        frames = [f for _, f in job.frames]
        # the violence model needs no tracks, so it runs while the tracker catches up
        began = time.perf_counter()
        score, attention = self.models.violence(frames)
        self.timings["violence"].append(time.perf_counter() - began)
        deadline = time.monotonic() + 3.0  # let the tracker reach the end of the window
        while self._processed_ts < job.frames[-1][0] - 1e-6 and time.monotonic() < deadline and not self.stopping.is_set():
            time.sleep(0.02)
        captured = {ts for ts, _ in job.frames}
        records = [r for _, r in self.records.between(job.start, job.end) if r.ts in captured]
        tracked = window_tracks(records, job.end - job.start)

        began = time.perf_counter()
        times = [ts for ts, _ in job.frames]
        dense = on_every_frame(tracked, records, times, job.end - job.start)
        suspicious = self.models.suspicious_for(self.rules.rules.suspicious)  # None when this camera has it off
        with self.models.gpu:
            people = {} if suspicious is None else suspicious.window(dense, frames)
        self.timings["suspicious"].append(time.perf_counter() - began)
        fall_video = None
        opening = job.end - job.start < self.clock.size - 1e-3 and not job.final  # violence only: validated short (opening_window.py)
        if opening and getattr(self.models, "fall_video", None) is not None:
            fall_video = (0.0, self.models.thresholds["fall_video"])  # not judged yet
        elif getattr(self.models, "fall_video", None) is not None:
            began = time.perf_counter()
            boxes = [b for track in tracked["boxes"] for b in track if b is not None]
            p = self.models.fall_video(frames, boxes, self.models.gpu)
            fall_video = (p, self.models.thresholds["fall_video"])
            self.timings.setdefault("fall_video", deque(maxlen=2000)).append(time.perf_counter() - began)

        if job.generation < self._skip_before:  # another scene was chosen while this window was being scored
            return
        usual = self.decider.scene.cfg
        if job.final and not self._full_windows.get(job.generation):  # a clip of one window, as in file analysis
            self.decider.scene.cfg = replace(usual, persistence_windows=1)
        n = tracked["num_frames"]
        window, alerts = self.decider.step(
            self.counts["windows"], tracked, 0, n, job.end, score, attention, self.models.violence_name,
            people=people, suspicious_threshold=1.0 if suspicious is None else suspicious.threshold,
            **({} if fall_video is None else {"fall_video": fall_video}))
        self.decider.scene.cfg = usual
        self.counts["windows"] += 1
        if not opening:
            self._full_windows[job.generation] = self._full_windows.get(job.generation, 0) + 1
        now = time.monotonic()
        self.timings["delay"].append(now - job.ready)
        self.decisions.append({
            "wall": now, "time": dt.datetime.now().isoformat(timespec="seconds"), "start": job.start, "end": job.end,
            "level": window["level"], "module": window["module"], "category": window["category"],
            "track_id": window["track_id"], "why": window["why"], "violence_score": score,
            "fall_score": window["fall_score"], "suspicious_score": window.get("suspicious_score", 0.0),
            "people": len(tracked["track_ids"]), "frames": len(frames), "tracked_frames": n, "delay_s": now - job.ready})
        self._decided_generation = job.generation
        self.history.append({"wall": now, "time": self.decisions[-1]["time"], "violence": score,
                             "fall": None if opening else window["fall_score"], "suspicious": window.get("suspicious_score", 0.0), "help": self.signs.help_share()})
        reports = {name: dict(info, threshold=self._threshold(name, info)) for name, info in window["modules"].items()}
        self._add_signs(reports, tracked)
        while self.rule_events:
            event = self.rule_events.popleft()
            reports[event.kind] = {"level": "Potential", "category": event.kind, "reason": event.reason,
                                   "person": event.person, "score": None, "threshold": None, "event_s": event.t,
                                   "attribution": "zone rule" if event.zone else "scene change rule",
                                   "mark": {"t": event.t, "box": list(event.box), "zone": next(
                                       (z.polygon for z in self.rules.rules.zones if z.name == event.zone), None)}}
        for change in self.incidents.update(job.end, reports):
            self._apply(change, job, times)
        self._busy.discard("scoring")

    def _add_signs(self, reports: dict[str, dict[str, Any]], tracked: Mapping[str, Any]) -> None:
        """Distress signs of this window: one report per person, or part of the fall incident that is already open."""
        lying = reports["distress"]
        if lying.get("category") == "lying down" and lying.get("person") in tracked["track_ids"]:
            seen = [b for b in tracked["boxes"][tracked["track_ids"].index(lying["person"])] if b is not None]
            if seen and self.signs.resting(np.asarray(seen[-1]), (tracked["height"], tracked["width"])):
                reports["distress"] = {"level": "Normal", "category": None}  # in bed, not on the floor
        fall = self.incidents.open.get("distress")
        for r in self.signs.take():
            info = {"level": r["level"], "category": r["category"], "score": None, "threshold": None,
                    "person": ",".join(r["ids"]), "reason": r["reason"], "attribution": "scored individually",
                    "event_s": max(0.0, r["at"] - r["seconds"])}
            same = fall is not None and (set(r["ids"]) & set(fall.people) or r["born"] >= fall.started - 1.0)
            if "down" in r["signs"] and same:
                # fell, and has not got up: the same event for the operator, now urgent. The fall model may still be firing
                now = reports["distress"]
                reports["distress"] = dict(info if now["level"] == "Normal" else now, level="Critical", category=fall.category, follow_up=True,
                                           reason=f"{fall.category.capitalize()}, then {r['reason'][0].lower()}{r['reason'][1:]}")
            else:
                reports[f"{SIGN}{r['number']}"] = info

    def set_rules(self, rules: CameraRules) -> None:
        """New zones from the editor: take effect on the next frame, starting from a clean slate."""
        self.rules = BehaviourRules(rules)
        self.signs = for_camera(rules)
        self.rule_events.clear()
        if getattr(self.models, "thresholds", None) is not None:
            presets.apply(self.models, self.decider, rules.sensitivity)

    def _threshold(self, module: str, info: Mapping[str, Any]) -> float | None:
        th = self.models.thresholds
        if module == "violence":
            return th["violence_critical" if info["level"] == "Critical" else "violence_potential"]
        if module == "suspicious":
            expert = self.models.suspicious_for(self.rules.rules.suspicious)
            return th["suspicious"] if expert is None else expert.threshold
        if info.get("level") == "Watch":
            return None
        return th.get("fall_video", th["fall"]) if info.get("category") == "fall" else None

    def _settings(self) -> dict[str, Any]:
        """What was in force when an alert was raised."""
        return {"thresholds": dict(self.models.thresholds), "sensitivity": self.rules.rules.sensitivity,
                "window_s": self.size, "stride_s": self.stride, "sign_seconds": dict(self.signs.cfg.hold_s)}

    def _apply(self, change: Change, job: Job, times: list[float]) -> None:
        """Write one incident change to the log and ask for evidence and a message when it opens or gets worse."""
        incident, now = change.incident, dt.datetime.now().isoformat(timespec="seconds")
        if change.kind == "closed":
            self.store.update(incident.row, status="closed")
            return
        values = {"category": incident.category, "level": incident.level, "ended": now, "stream_end": job.end,
                  "peak_score": incident.peak_score, "threshold": incident.threshold, "person": incident.person,
                  "reason": incident.reason, "status": "open"}
        if change.kind == "opened":
            incident.row = self.store.add(
                camera=self.cfg["camera"]["name"], module=module_name(incident.module), started=now,
                stream_start=incident.started, attribution=incident.attribution, evidence={},
                model_version=self.models.version, settings=self._settings(), **values)
            self.counts["alerts"] += 1
            if hasattr(self.source, "begun"):
                self.alert_after[incident.row] = round(job.end - self.source.begun(job.end), 1)
        else:
            self.store.update(incident.row, **values)
        if change.kind == "updated":
            return
        distress = module_name(incident.module) == "Distress"
        alert = {"module": module_name(incident.module), "level": incident.level, "category": incident.category,
                 "track_id": change.info.get("person"), "rule_fired": incident.reason, "stream_s": job.end,
                 "cue": incident.category if distress else "",
                 "event_s": change.info.get("event_s") if distress else None,
                 "mark": change.info.get("mark"), "expert_scores": {}, "timestamp": now, "attribution": {"attribution_label": incident.attribution}}
        message = dict(alert)
        if incident.module == "violence":  # nobody is named before the hiding test has run
            message.update(track_id=None, attribution={"attribution_label": "see the incident on screen"})
        self.to_notify.put((incident.row, message))
        if incident.module == "suspicious" and self.decider.heat is not None:
            alert["heat"] = self.decider.heat
        if incident.module != "violence":  # only the violence heatmap needs the window's frames again
            job = replace(job, frames=job.frames[:1])
        pending = Pending(incident.row, alert, job, times)
        self._pending.append(pending)
        skipped = self.to_explain.put(pending)
        if skipped is not None:  # too many at once: no heatmap for the oldest, but keep its clip
            skipped.alert.pop("heat", None)
            self._queue_save(skipped)

    def _queue_save(self, pending: Pending) -> None:
        pending.job.frames = pending.job.frames[:1]  # the frames are no longer needed
        lost = self.to_save.put(pending)
        if lost is not None:
            self._pending.remove(lost)

    def _notify(self) -> None:
        item = self.to_notify.get()
        if item is None:
            return
        done = self.notifier.offer(*item)
        if done:
            self.store.update(item[0], notified=done)

    # ---- explanation and evidence ----------------------------------------
    def _explain(self) -> None:
        self._busy.discard("explain")
        item = self.to_explain.get()
        if item is None:
            return
        self._busy.add("explain")
        began = time.perf_counter()
        person = item.alert.pop("heat", None)
        try:
            if person is not None and item.times:
                height, width = item.job.frames[0][1].shape[:2]
                item.heat = self._fit(person_heat(person, item.times, (height, width)))
            elif item.alert["module"] == "Violence":
                # who first: it is what the guard is waiting for, and the heatmap is the slower of the two
                self._who(item, self.models.violence_picks(len(item.job.frames)))
                self.store.update(item.incident, who=item.alert["who"])
                picks, cams = self.models.heat([f for _, f in item.job.frames])
                item.heat = Heat(np.asarray([item.job.frames[p][0] for p in picks]), cams)
                self.live_heat = (item.job.end, cams.max(0).astype(np.float32))
        finally:  # evidence is saved even when the heatmap fails
            self.timings["explain"].append(time.perf_counter() - began)
            self._queue_save(item)
            self._busy.discard("explain")

    def _who(self, item: Pending, picks: Sequence[int]) -> None:
        """Hide each person, score again: name them only if that lowers the score more than hiding elsewhere does.
        The names replace the heuristic ones in the evidence; if nobody can be named, nobody is shown."""
        frames = [f for _, f in item.job.frames]
        records = self.records.between(item.job.start - 0.25, item.job.end + 0.25)
        stamps = np.asarray([ts for ts, _ in records])
        people: dict[str, dict[int, list[tuple[int, int, int, int]]]] = {}
        for n in sorted({int(p) for p in picks}):
            if not len(stamps):
                break
            nearest = int(np.argmin(np.abs(stamps - item.job.frames[n][0])))
            record = records[nearest][1]
            if abs(stamps[nearest] - item.job.frames[n][0]) > 0.25:
                continue
            h, w = frames[n].shape[:2]
            scale = w / record.shape[1]
            for tid, (box, _) in record.people.items():
                x1, y1, x2, y2 = (int(v * scale) for v in box)
                people.setdefault(tid, {})[n] = [(max(x1, 0), max(y1, 0), min(x2, w), min(y2, h))]
        found = blame(frames, people, lambda f: float(self.models.violence(f)[0]))
        item.alert["who"] = {"named": found["named"], "score": round(found["score"], 4),
                             "hidden_score": None if found["hidden_score"] is None else round(found["hidden_score"], 4),
                             "elsewhere_score": round(min(found["random_scores"]), 4) if found["random_scores"] else None,
                             "people_tested": found["tested"]}
        item.alert["track_id"] = ",".join(found["named"])
        item.alert["attribution"] = {"attribution_label": "hiding test" if found["named"] else "could not tell who"}

    def _fit(self, heat: Heat) -> Heat:
        """Full-frame heatmaps shrunk to the size of the buffered frames."""
        width = self.ev["width"]
        height, w = heat.cams.shape[1:]
        if w <= width:
            return heat
        size = (width, round(height * width / w))
        return Heat(heat.times, np.stack([cv2.resize(c, size) for c in heat.cams]))

    def _save(self) -> None:
        item = self.to_save.get(timeout=0.2)
        if item is not None:
            self._waiting.append(item)
        for p in list(self._waiting):
            end = p.alert["stream_s"] + self.ev["after_s"]
            latest = self.jpegs.last_ts() or 0.0
            stalled = self._last_frame is not None and time.monotonic() - self._last_frame > self.ev["after_s"]
            if latest < end and not self.input_ended and not stalled and not self.stopping.is_set():
                continue
            began = time.perf_counter()
            try:
                self._write(p)
            finally:
                self._waiting.remove(p)
                self._pending.remove(p)
                self.timings["evidence"].append(time.perf_counter() - began)
            storage = self.cfg["storage"]
            self.store.clean(storage["max_age_days"], storage["max_total_mb"])

    def _write(self, p: Pending) -> None:
        start, end = p.alert["stream_s"] - self.ev["before_s"], p.alert["stream_s"] + self.ev["after_s"]
        clip = self.jpegs.between(start, end + 1e-3)
        if not clip:
            return
        records = [r for _, r in self.records.between(start, end + 1e-3)]
        width = cv2.imdecode(np.frombuffer(clip[0][1], np.uint8), cv2.IMREAD_GRAYSCALE).shape[1]
        scale = width / records[0].shape[1] if records else 1.0
        heat = p.heat
        if heat is not None:
            heat = self._fit(heat)
        span = clip[-1][0] - clip[0][0]
        fps = (len(clip) - 1) / span if span > 0 else self.ev["fps"]  # the clip must play in real time
        files = write_evidence(self.store.evidence_folder(p.incident), p.alert, clip, records, scale, fps, heat)
        folder = self.store.evidence_folder(p.incident)
        sums = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                for name in files.values() if (folder / name).is_file()}
        extra = {"who": p.alert["who"]} if "who" in p.alert else {}
        self.store.update(p.incident, evidence=files, checksums=sums, **extra)

    # ---- status -----------------------------------------------------------
    def camera_state(self, now: float | None = None) -> str:
        now = time.monotonic() if now is None else now
        offline, delayed = self.health_cfg["offline_after_s"], self.health_cfg["delayed_after_s"]
        if self.stopping.is_set():
            return "STOPPED"
        if self.input_ended:
            return "ENDED"
        if self._last_frame is None:
            return "OFFLINE" if self._failures or now - self._started > offline + 10 else "STARTING"
        if now - self._last_frame > offline:
            return "OFFLINE"
        if self.picture.problem:
            return self.picture.problem.upper()
        if hasattr(self.source, "rules_at") and self._decided_generation != self.generation:
            return "STARTING"  # demo mode: the next scene is on, its first window is not complete yet
        if not self.decisions:
            late = self._first_frame is not None and now - self._first_frame > self.size + delayed
            return "DELAYED" if late else "STARTING"
        last = self.decisions[-1]
        old = now - last["wall"] > self.stride + delayed
        return "DELAYED" if old or last["delay_s"] > delayed else "LIVE"

    def status(self) -> dict[str, Any]:
        """Everything a screen needs. `level` is None whenever there is no fresh decision: never "Normal"."""
        now = time.monotonic()
        state = self.camera_state(now)
        last = self.decisions[-1] if self.decisions else None
        worst = self.incidents.worst()
        level = None
        if last is not None and state in ("LIVE", "ENDED"):
            level = worst.level if worst else "Normal"
        elif worst is not None and state == "DELAYED":
            level = worst.level  # an alarm is not withdrawn just because the next decision is late
        seconds = max(now - self._started, 1e-6)
        return {
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "camera": self.cfg["camera"]["name"],
            "source": self.source.label, "state": state,
            "scene": self.source.label if hasattr(self.source, "rules_at") else None,
            "scenes": self.source.scenes() if hasattr(self.source, "scenes") else None,
            "scene_index": getattr(self.source, "playing", None),
            "scene_credit": getattr(self.source, "credit", None), "stay": getattr(self.source, "stay", False),
            "added": self.source.added() if hasattr(self.source, "added") else [],
            "zone_drawn": self.source.drawn() if hasattr(self.source, "drawn") else False,
            "scene_s": None if self._last_ts is None or not hasattr(self.source, "begun") else round(
                self._last_ts - self.source.begun(self._last_ts), 1),
            "detected": self.detected(), "level": level, "decision": last,
            "delay_s": None if last is None else round(last["delay_s"], 2),
            "unknown_people": self.signs.unknown(),  # in view, but their body points are hidden
            "current_incident": None if worst is None else worst.row,
            "open_incidents": [i.row for i in list(self.incidents.open.values())],
            "decision_age_s": None if last is None else round(now - last["wall"], 1),
            "frame_age_s": None if self._last_frame is None else round(now - self._last_frame, 1),
            "uptime_s": round(seconds, 1), "counts": dict(self.counts),
            "dropped": {"tracking": self.to_track.dropped, "windows": self.to_score.dropped,
                        "explain": self.to_explain.dropped, "evidence": self.to_save.dropped},
            "queues": {"tracking": len(self.to_track), "windows": len(self.to_score),
                       "explain": len(self.to_explain), "evidence": len(self.to_save)},
            "workers": {w.name: w.health() | {"last_error": w.last_error and redact_paths(w.last_error)}
                        for w in self.workers},
        }

"""The live engine with a fake camera and fake models: failures, dropping, clean shutdown."""
from __future__ import annotations

import copy
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.fusion.alerts import load_alerts_config
from src.live.buffers import DropQueue, TimedRing
from src.live.config import load_live_config
from src.live.engine import Engine
from src.live.sources import CaptureSource, Source, make_source, mask_url
from src.live.store import IncidentStore
from src.live.windows import WindowClock
from src.rules.zones import CameraRules


class Camera(Source):
    """A scripted camera: `mode` can be changed while it runs."""

    def __init__(self, fps: float = 20.0) -> None:
        super().__init__("fake camera")
        self.fps, self.mode, self.opens, self.n = fps, "ok", 0, 0
        self.still = np.full((90, 160, 3), 128, np.uint8)
        self.began = time.monotonic()
        self.rng = np.random.default_rng(0)

    def open(self) -> bool:
        self.opens += 1
        return self.mode != "dead"

    def read(self):
        time.sleep(1.0 / self.fps)
        if self.mode == "dead":
            return None
        self.n += 1
        if self.mode == "frozen":
            frame = self.still
        elif self.mode == "black":
            frame = np.zeros_like(self.still)
        else:
            frame = self.rng.integers(60, 200, self.still.shape, np.uint8)
        return frame, time.monotonic() - self.began


class Models:
    def __init__(self) -> None:
        self.gpu = threading.Lock()
        self.alert_cfg = replace(load_alerts_config(), t1_potential=0.5, t2_critical=0.9, release_threshold=0.3)
        self.fall_model, self.violence_name, self.version = None, "fake", "test"
        self.thresholds = {"violence_potential": 0.5, "violence_critical": 0.9, "fall": 0.5, "suspicious": 0.9}
        self.score, self.sleep, self.fail, self.calls, self.people = 0.0, 0.0, 0, 0, 0
        outer = self

        class Suspicious:
            threshold = 0.9

            def window(self, tracked, frames):
                outer.watched += 1
                return {"scene": {"class": "Suspicious", "p": 0.95, "whole_view": True}}

        self.suspicious = Suspicious()
        self.detect = lambda frame: []
        self.watched = 0

    def suspicious_for(self, mode):
        return self.suspicious if mode == "person" else None

    def new_tracker(self):
        class Tracker:
            def update_tracks(self, raw, frame=None, others=None):
                return []

        return Tracker()

    def violence(self, frames):
        self.calls += 1
        if self.fail:
            self.fail -= 1
            raise RuntimeError("scorer crashed")
        time.sleep(self.sleep)
        return self.score, None

    def violence_picks(self, count):
        return range(count)

    def heat(self, frames):
        return np.arange(2), np.zeros((2, 90, 160), np.float32)


def config(tmp_path: Path) -> dict:
    cfg = copy.deepcopy(load_live_config())
    cfg["windows"] = {"seconds": 1.0, "stride_seconds": 0.5, "min_frames": 4}
    cfg["health"].update(offline_after_s=0.4, delayed_after_s=1.0, frozen_after_s=0.4, black_after_s=0.4,
                         reconnect_first_s=0.1, reconnect_max_s=0.4)
    cfg["evidence"].update(before_s=1.0, after_s=0.5)
    cfg["storage"]["folder"] = str(tmp_path)
    return cfg


def wait(condition, timeout: float = 8.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def running(tmp_path: Path):
    camera, models = Camera(), Models()
    engine = Engine(camera, config(tmp_path), models, IncidentStore(tmp_path))
    engine.start()
    assert wait(lambda: engine.status()["state"] == "LIVE")
    yield engine, camera, models
    assert engine.stop(), "a worker did not stop"
    assert not any(w.is_alive() for w in engine.workers)


def test_empty_scene_is_scored_and_normal(running) -> None:
    engine, _, models = running
    status = engine.status()
    assert status["level"] == "Normal" and status["decision"]["people"] == 0 and models.calls >= 1


def test_dead_camera_is_offline_never_normal_and_reconnects(running) -> None:
    engine, camera, _ = running
    camera.mode = "dead"
    assert wait(lambda: engine.status()["state"] == "OFFLINE")
    assert engine.status()["level"] is None
    assert wait(lambda: camera.opens >= 3)
    before = engine.counts["windows"]
    camera.mode = "ok"
    assert wait(lambda: engine.status()["state"] == "LIVE" and engine.counts["windows"] > before)


@pytest.mark.parametrize("mode", ["frozen", "black"])
def test_bad_picture_is_reported_and_not_scored(running, mode: str) -> None:
    engine, camera, _ = running
    camera.mode = mode
    assert wait(lambda: engine.status()["state"] == mode.upper())
    assert engine.status()["level"] is None
    scored = engine.counts["windows"]
    assert wait(lambda: engine.counts["skipped_windows"] >= 2)
    assert engine.counts["windows"] <= scored + 1
    camera.mode = "ok"
    assert wait(lambda: engine.status()["state"] == "LIVE")


def test_windows_follow_time_when_the_frame_rate_changes(running) -> None:
    engine, camera, _ = running
    camera.fps = 8.0
    start = len(engine.decisions)
    assert wait(lambda: len(engine.decisions) >= start + 5)
    last = list(engine.decisions)[-3:]
    assert all(abs((d["end"] - d["start"]) - 1.0) < 1e-6 for d in last)
    assert all(abs((b["end"] - a["end"]) - 0.5) < 1e-6 for a, b in zip(last, last[1:]))
    assert last[-1]["frames"] < 12  # about 8 frames in a 1 s window


def test_crashed_scorer_is_restarted(running) -> None:
    engine, _, models = running
    models.fail = 1
    assert wait(lambda: engine.status()["workers"]["scoring"]["restarts"] == 1)
    before = engine.counts["windows"]
    assert wait(lambda: engine.counts["windows"] >= before + 2)


def test_slow_scorer_drops_windows_instead_of_falling_behind(running) -> None:
    engine, _, models = running
    models.sleep = 1.2  # a window arrives every 0.5 s
    assert wait(lambda: engine.to_score.dropped >= 3, timeout=15)
    assert max(engine.timings["delay"]) < 4.0
    assert len(engine.to_score) <= 2


def test_violence_raises_one_incident_with_evidence(running) -> None:
    engine, _, models = running
    models.score = 0.95
    assert wait(lambda: engine.store.recent() and engine.store.recent()[0]["evidence"])
    time.sleep(1.5)  # it goes on; no repeat
    rows = engine.store.recent()
    assert len(rows) == 1 and rows[0]["level"] == "Critical" and rows[0]["module"] == "Violence"
    folder = engine.store.evidence_folder(rows[0]["id"])
    assert (folder / "clip.mp4").is_file() and (folder / "key.jpg").is_file()


def test_stopping_saves_the_evidence_still_waiting(tmp_path: Path) -> None:
    models, cfg = Models(), config(tmp_path)
    cfg["evidence"]["after_s"] = 60.0  # far longer than the test runs
    models.score = 0.95
    engine = Engine(Camera(), cfg, models, IncidentStore(tmp_path))
    engine.start()
    assert wait(lambda: engine.store.recent())
    assert engine.stop()
    assert engine.store.recent()[0]["evidence"].get("clip") == "clip.mp4"


def test_window_clock_matches_the_file_pipeline_grid() -> None:
    clock = WindowClock(5.0, 2.5)
    got = [w for i in range(181) for w in clock.push(i / 25)] + clock.finish(181 / 25)
    assert [(round(a * 25), round(b * 25)) for a, b in got] == [(0, 125), (56, 181)]  # as window_bounds(181, 25)
    from src.features.windows import window_bounds

    assert window_bounds(181, 25)[-1] == (56, 181)


def test_drop_queue_and_timed_ring() -> None:
    q: DropQueue = DropQueue(2)
    assert q.put(1) is None and q.put(2) is None and q.put(3) == 1 and q.dropped == 1 and q.get() == 2
    ring = TimedRing(1.0)
    for i in range(30):
        ring.add(i / 10, i)
    assert len(ring) == 11 and [x for _, x in ring.between(2.0, 2.3)] == [20, 21, 22]


def test_rtsp_password_is_never_shown() -> None:
    url = "rtsp://admin:s3cr@t@192.168.1.5:554/stream"
    assert "s3cr" not in mask_url(url) and "admin:***@192.168.1.5" in mask_url(url)
    source = make_source(url)
    assert isinstance(source, CaptureSource) and "s3cr" not in source.label
    with pytest.raises(FileNotFoundError) as err:
        make_source("file:/Users/nobody/private/clip.mp4")
    assert "/Users" not in str(err.value)
    with pytest.raises(ValueError):
        make_source("banana")


def test_old_and_excess_evidence_is_deleted_but_the_record_stays(tmp_path: Path) -> None:
    store = IncidentStore(tmp_path)
    ids = [store.add(category="fall", level="Critical") for _ in range(3)]
    for k, i in enumerate(ids):
        folder = store.evidence_folder(i)
        folder.mkdir()
        (folder / "clip.mp4").write_bytes(b"0" * 1_000_000)
        import os

        os.utime(folder, (1000 + k, 1000 + k))
    assert store.clean(max_age_days=1e9, max_total_mb=2.5) == [f"incident_{ids[0]}"]
    assert store.clean(max_age_days=1.0, max_total_mb=100) == [f"incident_{i}" for i in ids[1:]]
    assert len(store.recent()) == 3


def test_suspicious_activity_runs_only_when_the_camera_asks_for_it(running) -> None:
    engine, _, models = running
    windows = engine.counts["windows"]
    assert wait(lambda: engine.counts["windows"] >= windows + 3)
    assert models.watched == 0 and "suspicious" not in engine.incidents.open
    engine.set_rules(CameraRules(suspicious="person"))
    assert wait(lambda: "suspicious" in engine.incidents.open)
    assert engine.incidents.open["suspicious"].level == "Watch"  # never an alarm


def start(camera, tmp_path: Path, models=None) -> Engine:
    engine = Engine(camera, config(tmp_path), models or Models(), IncidentStore(tmp_path))
    engine.start()
    return engine


class Acting(Models):
    """Fake detector and tracker: one person who does what `act(seconds)` says, as (box, body points) or None."""

    def __init__(self, act) -> None:
        super().__init__()
        self.act, self.began = act, None

    def new_tracker(self):
        outer = self

        class Track:
            track_id, time_since_update = 1, 0

            def __init__(self, box, points) -> None:
                self.box, self.points = box, points

            def get_det_supplementary(self):
                return self.points

            def to_ltrb(self, orig=True):
                return self.box

            def is_confirmed(self):
                return True

        class Tracker:
            def update_tracks(self, raw, frame=None, others=None):
                outer.began = outer.began or time.monotonic()
                got = outer.act(time.monotonic() - outer.began)
                return [] if got is None else [Track(*got)]

        return Tracker()


def person(points) -> tuple:
    """A 60-pixel person for the 160x90 fake picture, from (x, y) by joint name."""
    base = {0: (80, 12), 5: (86, 20), 6: (74, 20), 7: (88, 30), 8: (72, 30), 9: (88, 40), 10: (72, 40), 11: (84, 40),
            12: (76, 40), 13: (84, 55), 14: (76, 55), 15: (84, 70), 16: (76, 70)} | points
    k = np.zeros((17, 3), np.float32)
    for j, (x, y) in base.items():
        k[j] = x, y, 0.9
    return [66.0, 6.0, 94.0, 74.0], k


def test_a_call_for_help_is_one_incident_that_grows_from_watch_to_an_alert(tmp_path):
    models = Acting(lambda t: person({9: (92, 4), 10: (68, 4)}))
    e = start(Camera(), tmp_path, models)
    try:
        assert wait(lambda: any(r["level"] == "Potential" for r in e.store.recent(5)), 12)
        rows = e.store.recent(5)
        assert len(rows) == 1 and rows[0]["module"] == "Distress" and rows[0]["category"] == "Calling for help"
        assert "Both hands held up for" in rows[0]["reason"]
    finally:
        assert e.stop()
    assert e.store.recent(1)[0]["evidence"]


def test_a_sign_switched_off_for_the_camera_raises_nothing(tmp_path):
    e = start(Camera(), tmp_path, Acting(lambda t: person({9: (92, 4), 10: (68, 4)})))
    e.set_rules(CameraRules(signs={s: {"on": False, "seconds": 2.0} for s in ("help", "down", "protective")}))
    try:
        time.sleep(4.0)
        assert not e.store.recent(5)
    finally:
        assert e.stop()


def test_lying_still_after_a_fall_stays_one_incident(tmp_path):
    e = start(Camera(), tmp_path)
    try:
        e.incidents.update(0.0, {"distress": {"level": "Critical", "category": "fall", "score": 0.9, "person": "1",
                                              "reason": "fall by ID 1", "event_s": 0.0}})
        sign = {"number": 1, "born": 5.0, "seconds": 12.0, "at": 12.0, "ids": ["1", "4"], "level": "Potential", "points": 2,
                "category": "Person down, not moving", "reason": "Lying and hardly moving for 12 seconds",
                "signs": {"down": {}}}
        e.signs.take = lambda: [sign]
        reports = {"distress": {"level": "Normal", "category": None}}
        e._add_signs(reports, {"track_ids": []})
        assert list(reports) == ["distress"] and reports["distress"]["level"] == "Critical"
        assert reports["distress"]["reason"] == "Fall, then lying and hardly moving for 12 seconds"
        firing = {"distress": {"level": "Critical", "category": "fall", "score": 0.99, "reason": "fall by ID 1", "person": "1"}}
        e._add_signs(firing, {"track_ids": []})  # the fall model has not calmed down yet: still said
        assert firing["distress"]["reason"].startswith("Fall, then lying") and firing["distress"]["score"] == 0.99
        sign["born"], sign["ids"] = -20.0, ["7"]  # somebody else, who was there before the fall
        reports = {"distress": {"level": "Normal", "category": None}}
        e._add_signs(reports, {"track_ids": []})
        assert "sign 1" in reports and reports["distress"]["level"] == "Normal"
    finally:
        assert e.stop()


def test_opening_windows_start_at_the_beginning_and_do_not_move_the_grid() -> None:
    from src.live.windows import WindowClock

    clock = WindowClock(5.0, 2.5, (3.0, 2.0))
    got = [w for n in range(0, 301) for w in clock.push(n / 30)]
    assert [(round(a, 2), round(b, 2)) for a, b in got] == [(0, 2), (0, 3), (0, 5), (2.5, 7.5), (5, 10)]
    clock.reset()
    assert [w for n in range(61) for w in clock.push(n / 30)] == [(0.0, 2.0)]  # again after a gap


def test_a_very_slow_video_still_gives_enough_pictures_for_a_decision(tmp_path: Path) -> None:
    import cv2

    from src.live.sources import FileSource

    path = tmp_path / "slow.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (64, 48))
    for n in range(6):
        out.write(np.full((48, 64, 3), 30 * n, np.uint8))
    out.release()
    source = FileSource(path, speed=0.0)
    assert source.open()
    got = []
    while (item := source.read()) is not None:
        got.append(item)
    assert len(got) == 24 and [round(ts, 3) for _, ts in got[:3]] == [0.0, 0.125, 0.25]  # 3 seconds at 8 a second
    assert np.array_equal(got[0][0], got[3][0]) and not np.array_equal(got[3][0], got[4][0])


def test_a_violence_message_names_nobody(running) -> None:
    engine, _, models = running
    sent: list[dict] = []
    engine.notifier.offer = lambda row, record: sent.append(dict(record)) or "dry run"
    models.score = 0.95
    assert wait(lambda: sent)
    assert sent[0]["module"] == "Violence" and sent[0]["track_id"] is None
    assert sent[0]["attribution"]["attribution_label"] == "see the incident on screen"

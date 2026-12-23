"""Simulated streams: one incident per event, recovery, no repeats, overlap; reviews and messages."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from src.app.pipeline import WindowDecider
from src.fusion.alerts import load_alerts_config
from src.live.incidents import IncidentManager
from src.live.notify import Notifier
from src.live.store import IncidentStore

CFG = replace(load_alerts_config(), t1_potential=0.5, t2_critical=0.9, release_threshold=0.3)


def _window(down: bool, tid: str, drop: bool = False) -> dict:
    """150 frames of one person: upright, lying, or going down during the window."""
    k = np.zeros((150, 17, 3))
    for t in range(150):
        low = down and (not drop or t >= 75)
        k[t, [11, 12]] = (20.0, 50.0 if low else 30.0, 1.0)
        k[t, [5, 6]] = (50.0, 50.0, 1.0) if low else (20.0, 10.0, 1.0)
    return {"fps": 30.0, "num_frames": 150, "track_ids": [tid], "tracks": [k], "boxes": [[[5, 5, 55, 55]] * 150]}


def _run(stream: list, close_after: float = 30.0) -> "tuple[list, IncidentManager]":
    """stream: per window (violence score, person window, suspicious (id, p) or None). Windows are 2.5 s apart."""
    decider, manager, changes = WindowDecider(alert_cfg=CFG), IncidentManager(close_after), []
    for i, (score, tracked, suspicious) in enumerate(stream):
        t = 5.0 + 2.5 * i
        people = None if suspicious is None else {suspicious[0]: {"class": "Robbery", "p": suspicious[1]}}
        window, _ = decider.step(i, tracked, 0, 150, t, score, None, "fake", people, 0.9)
        changes += [(t, c.kind, c.incident.module, c.incident.level, c.incident.category, c.incident.person)
                    for c in manager.update(t, window["modules"])]
    return changes, manager


def _kinds(changes: list, kind: str) -> list:
    return [(module, level) for _, k, module, level, *_ in changes if k == kind]


QUIET = (0.1, _window(False, "1"), None)


def test_one_fight_is_one_incident_that_escalates_and_closes() -> None:
    stream = [QUIET] * 2 + [(0.6, _window(False, "1"), None)] * 4 + [(0.95, _window(False, "1"), None)] * 4 + [QUIET] * 14
    changes, manager = _run(stream)
    assert _kinds(changes, "opened") == [("violence", "Potential")]
    assert _kinds(changes, "escalated") == [("violence", "Critical")]
    assert _kinds(changes, "closed") == [("violence", "Critical")] and not manager.open


def test_a_dip_shorter_than_the_closing_time_is_the_same_incident() -> None:
    stream = [(0.95, _window(False, "1"), None)] * 3 + [QUIET] * 4 + [(0.95, _window(False, "1"), None)] * 3
    changes, _ = _run(stream)
    assert len(_kinds(changes, "opened")) == 1


def test_a_second_event_after_a_long_quiet_is_a_new_incident() -> None:
    fight = [(0.95, _window(False, "1"), None)] * 3
    changes, _ = _run(fight + [QUIET] * 16 + fight)
    assert len(_kinds(changes, "opened")) == 2 and len(_kinds(changes, "closed")) == 1


def test_a_fall_during_violence_is_its_own_incident_and_survives_new_ids() -> None:
    fight = (0.95, _window(False, "1"), None)
    stream = [fight] * 3 + [(0.95, _window(True, "1", drop=True), None)] + \
             [(0.95, _window(True, str(n)), None) for n in range(2, 6)]  # still down, a new tracker ID each window
    changes, manager = _run(stream)
    assert _kinds(changes, "opened") == [("violence", "Critical"), ("distress", "Critical")]
    assert set(manager.open) == {"violence", "distress"}
    assert manager.open["distress"].category == "fall" and manager.open["distress"].people[0] == "1"


def test_suspicious_is_watch_and_one_incident_across_ids() -> None:
    stream = [(0.1, _window(False, "1"), (str(n), 0.97)) for n in range(1, 9)]
    changes, manager = _run(stream)
    assert _kinds(changes, "opened") == [("suspicious", "Watch")]
    assert manager.open["suspicious"].level == "Watch" and len(manager.open["suspicious"].people) == 8


def test_reviews_are_saved_and_first_acknowledgement_kept(tmp_path: Path) -> None:
    store = IncidentStore(tmp_path)
    one = store.add(category="fall", level="Critical")
    assert store.acknowledge(one)
    first = store.get(one)["acknowledged_at"]
    assert store.review(one, "false alarm") and not store.review(999, "confirmed")
    row = store.get(one)
    assert row["review"] == "false alarm" and row["acknowledged_at"] == first
    store.close()
    assert IncidentStore(tmp_path).get(one)["review"] == "false alarm"


def test_one_message_per_incident_dry_run_and_rate_limit() -> None:
    sent: list = []
    now = [0.0]
    notifier = Notifier({"send": False, "min_level": "Potential", "max_per_hour": 2},
                        lambda message, dry_run: sent.append((message, dry_run)), lambda: now[0])
    record = {"module": "Violence", "level": "Potential", "category": "violence", "rule_fired": "score 0.6"}
    assert notifier.offer(1, record) == "dry run" and notifier.offer(1, record | {"level": "Critical"}) is None
    assert notifier.offer(2, record | {"level": "Watch"}) is None
    assert notifier.offer(3, record) == "dry run" and notifier.offer(4, record) == "rate limited"
    now[0] = 3601.0
    assert notifier.offer(5, record) == "dry run"
    assert len(sent) == 3 and all(dry for _, dry in sent) and "UniGuard" in sent[0][0]


def test_escalating_keeps_the_highest_score_of_the_same_category():
    manager = IncidentManager()
    report = {"category": "violence", "reason": "r"}
    manager.update(5.0, {"violence": report | {"level": "Potential", "score": 0.9}})
    change, = manager.update(7.5, {"violence": report | {"level": "Critical", "score": 0.8}})
    assert change.kind == "escalated" and change.incident.peak_score == 0.9

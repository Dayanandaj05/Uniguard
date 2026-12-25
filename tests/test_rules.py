"""Behaviour rules on made-up boxes and pictures (logic tests, not accuracy)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from src.rules.engine import BehaviourRules
from src.rules.people import PeopleRules
from src.rules.zones import CameraRules, Zone, allowed_now, inside, load, save, validate

SHAPE = (100, 100)
RIGHT = [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]


def box(x: float, y: float = 80.0) -> tuple:
    return (x - 5, y - 40, x + 5, y)


def run(rules: PeopleRules, path: list, track: str = "1", t0: float = 0.0, clock=None) -> list:
    events = []
    for i, x in enumerate(path):
        events += rules.step(t0 + i * 0.2, {track: box(x)} if x is not None else {}, SHAPE, clock)
    return events


def test_inside_and_hours() -> None:
    assert inside((0.7, 0.5), RIGHT) and not inside((0.3, 0.5), RIGHT)
    night = [["22:00", "06:00"]]
    assert allowed_now(night, dt.datetime(2026, 1, 1, 23, 0)) and allowed_now(night, dt.datetime(2026, 1, 1, 5, 0))
    assert not allowed_now(night, dt.datetime(2026, 1, 1, 12, 0))


def test_entry_once_per_visit_and_again_after_leaving() -> None:
    rules = PeopleRules(CameraRules([Zone("store", RIGHT, entry=True)]))
    path = [20] * 5 + [70] * 20 + [20] * 25 + [70] * 10
    assert [e.kind for e in run(rules, path)] == ["entry", "entry"]


def test_flicker_over_the_line_says_nothing() -> None:
    rules = PeopleRules(CameraRules([Zone("store", RIGHT, entry=True)]))
    assert run(rules, [20] * 40 + [52] + [20] * 10) == []


def test_new_id_after_a_gap_is_the_same_visit() -> None:
    rules = PeopleRules(CameraRules([Zone("store", RIGHT, entry=True, loiter_s=4)]))
    events = run(rules, [70] * 12) + run(rules, [None] * 4, t0=2.4) + run(rules, [71] * 20, track="9", t0=3.2)
    assert [e.kind for e in events] == ["entry", "loitering"]
    assert events[1].person == "9"


def test_loitering_needs_the_time_and_ignores_expected_places() -> None:
    bench = Zone("bench", [[0.8, 0], [1, 0], [1, 1], [0.8, 1]], ignore=True)
    rules = PeopleRules(CameraRules([Zone("hall", RIGHT, loiter_s=3), bench]))
    assert run(rules, [60] * 10) == []
    assert [e.kind for e in run(rules, [90] * 40, track="2", t0=100)] == []
    assert [e.kind for e in run(rules, [60] * 40, track="3", t0=200)] == ["loitering"]


def test_after_hours() -> None:
    rules = PeopleRules(CameraRules([Zone("office", RIGHT, hours=[["08:00", "18:00"]])]))
    assert run(rules, [70] * 10, clock=dt.datetime(2026, 1, 1, 12, 0)) == []
    events = run(rules, [70] * 10, track="2", t0=50, clock=dt.datetime(2026, 1, 1, 22, 0))
    assert [e.kind for e in events] == ["after_hours"]


def scene(with_object: bool) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.full((288, 384, 3), 120, np.uint8) + rng.integers(0, 4, (288, 384, 3), dtype=np.uint8)
    if with_object:
        img[200:230, 180:220] = 30
    return img


@pytest.mark.parametrize("kind", ["left", "removed"])
def test_object_left_or_removed_is_reported_once(kind: str) -> None:
    rules = BehaviourRules(CameraRules(left_object_s=5, removed_object_s=5))
    before, after = scene(kind == "removed"), scene(kind == "left")
    events = []
    for i in range(150):  # 30 s at 5 fps; the change happens at 8 s
        events += rules.step(i * 0.2, before if i < 40 else after, {})
    assert [e.kind for e in events] == [kind]
    x0, y0, x1, y1 = events[0].box
    assert abs((x0 + x1) / 2 - 200) < 15 and abs((y0 + y1) / 2 - 215) < 15
    assert 13 <= events[0].t <= 16


def test_a_person_standing_still_is_not_an_object() -> None:
    rules = BehaviourRules(CameraRules(left_object_s=5))
    events = []
    for i in range(150):
        events += rules.step(i * 0.2, scene(i >= 40), {"1": (170, 180, 230, 240)} if i >= 40 else {})
    assert events == []


def test_light_change_is_not_an_object() -> None:
    rules = BehaviourRules(CameraRules(left_object_s=5, removed_object_s=5))
    events = []
    for i in range(150):
        img = scene(False) if i < 40 else (scene(False).astype(int) + 50).astype(np.uint8)
        events += rules.step(i * 0.2, img, {})
    assert events == []


def test_settings_round_trip_and_bad_input(tmp_path) -> None:
    rules = validate({"zones": [{"name": "till", "polygon": RIGHT, "loiter_s": 30}], "left_object_s": 20})
    save(tmp_path / "c.json", rules)
    assert load(tmp_path / "c.json") == rules
    assert load(tmp_path / "none.json") == CameraRules()
    for bad in ({"zones": [{"name": "", "polygon": RIGHT}]}, {"zones": [{"name": "a", "polygon": [[0, 0], [2, 2], [1, 1]]}]},
                {"zones": [{"name": "a", "polygon": RIGHT, "hours": [["8", "9"]]}]}, {"left_object_s": 0}):
        with pytest.raises(ValueError):
            validate(bad)

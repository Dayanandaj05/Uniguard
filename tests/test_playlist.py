"""Demo mode's playlist source: scene order, time gaps, repeats and per-scene camera settings."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.live.playlist import GAP_S
from src.live.sources import make_source


def clip(path: Path, frames: int) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(frames):
        out.write(np.zeros((48, 64, 3), np.uint8))
    out.release()


def playlist(tmp_path: Path, items: list[dict]) -> str:
    path = tmp_path / "demo.json"
    path.write_text(json.dumps({"clips": items}))
    return f"demo:{path}"


def test_scenes_play_in_order_with_a_gap_and_their_own_rules(tmp_path: Path) -> None:
    clip(tmp_path / "a.mp4", 10)
    clip(tmp_path / "b.mp4", 5)
    zone = {"name": "door", "polygon": [[0, 0], [1, 0], [1, 1]], "entry": True}
    source = make_source(playlist(tmp_path, [
        {"file": "a.mp4", "title": "walk", "repeat": 2},
        {"file": "b.mp4", "title": "door", "simulated": True, "rules": {"zones": [zone]}}]), speed=0)
    assert source.open()
    seen = []
    while (got := source.read()) is not None:
        seen.append((got[1], source.label))
    times = [t for t, _ in seen]
    assert len(times) == 25 and times == sorted(times)
    assert times[20] - times[19] == pytest.approx(GAP_S)
    assert max(b - a for a, b in zip(times[:20], times[1:20])) < 0.11  # a repeat leaves no gap
    assert seen[0][1] == "Demo 1 of 2: walk" and seen[-1][1] == "Demo 2 of 2: door (SIMULATED)"
    assert not source.rules_at(1.0).zones and source.rules_at(times[-1]).zones[0].name == "door"


def test_a_missing_clip_is_refused_at_the_start(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nothing.mp4"):
        make_source(playlist(tmp_path, [{"file": "nothing.mp4", "title": "x"}]))


def test_an_alert_of_one_scene_does_not_reach_the_next(tmp_path: Path) -> None:
    from src.live.engine import Engine
    from src.live.store import IncidentStore
    from tests.test_live import Models, config, wait

    clip(tmp_path / "a.mp4", 40)
    clip(tmp_path / "b.mp4", 40)
    source = make_source(playlist(tmp_path, [{"file": "a.mp4", "title": "one"}, {"file": "b.mp4", "title": "two"}]))
    models, cfg = Models(), config(tmp_path)
    cfg["health"].update(black_after_s=99, frozen_after_s=99)
    models.score = 0.95
    engine = Engine(source, cfg, models, IncidentStore(tmp_path))
    engine.start()
    assert wait(lambda: engine.status()["level"] == "Critical")
    models.score = 0.0
    assert wait(lambda: "two" in engine.source.label)
    states = set()
    while engine.camera_state() != "ENDED":
        s = engine.status()
        if "two" in s["scene"]:
            states.add((s["state"], s["level"]))
    assert engine.stop()
    assert ("LIVE", "Normal") in states and not any(level == "Critical" for _, level in states)
    assert not any(state == "DELAYED" for state, _ in states)


def test_evidence_marks_the_object_a_rule_reacted_to(tmp_path: Path) -> None:
    from src.live.evidence import write_evidence

    grey = np.full((360, 640, 3), 90, np.uint8)
    frames = [(i / 10, cv2.imencode(".jpg", grey)[1].tobytes()) for i in range(20)]
    alert = {"module": "Object left", "level": "Potential", "category": "left", "track_id": "", "stream_s": 1.5,
             "rule_fired": "An unattended object has appeared", "mark": {"t": 1.2, "zone": None, "box": [200, 100, 260, 150]}}
    files = write_evidence(tmp_path / "e", alert, frames, [], 1.0, 10.0, None)
    key = cv2.imread(str(tmp_path / "e" / files["key_frame"]))
    picture = key[-360:].astype(int)  # below the caption
    assert np.abs(picture[96:99, 200:260] - 90).max() > 40 and np.abs(picture[200:300] - 90).max() < 10

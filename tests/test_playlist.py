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

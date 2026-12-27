"""Distress signs on a recording: same reports as live, and a fall followed by lying still stays one alert."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.app.signs import add_signs
from tests.test_signs import FPS, body, lying, wave


def recording(tmp_path: Path, person, seconds: float) -> tuple[Path, dict]:
    path, n = tmp_path / "v.mp4", int(seconds * FPS)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    for _ in range(n):
        out.write(np.full((480, 640, 3), 90, np.uint8))
    out.release()
    got = [person(i / FPS) for i in range(n)]
    return path, {"fps": FPS, "num_frames": n, "width": 640, "height": 480, "track_ids": ["1"],
                  "boxes": [[list(g[0]) for g in got]], "tracks": [np.array([g[1] for g in got])]}


def test_waving_in_a_recording_becomes_one_alert_with_its_reason(tmp_path: Path) -> None:
    alerts = add_signs([], *recording(tmp_path, wave, 8))
    assert len(alerts) == 1 and alerts[0]["category"] == "Calling for help" and alerts[0]["level"] == "Potential"
    assert alerts[0]["rule_fired"].startswith("One hand raised and waving for") and alerts[0]["event_s"] < 1.5


def test_lying_still_joins_the_alert_of_the_fall(tmp_path: Path) -> None:
    fall = {"module": "Distress", "cue": "fall", "level": "Critical", "timestamp": "video+5.00s", "rule_fired": "fall by ID 1"}
    alerts = add_signs([dict(fall)], *recording(tmp_path, lambda t: body() if t < 3 else lying(), 20))
    assert len(alerts) == 1 and "then lying and hardly moving" in alerts[0]["rule_fired"]
    assert [a["category"] for a in add_signs([], *recording(tmp_path, lambda t: lying(), 15))] == ["Person down, not moving"]

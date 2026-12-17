"""Posture cues on synthetic keypoints."""

from __future__ import annotations

import numpy as np

from src.app.pipeline import analyse
from src.experts.distress import distress_cues
from src.person.pose_rules import load_pose_rules_config

CFG = load_pose_rules_config()


def _person(wrist_y: float, frames: int = 60) -> np.ndarray:
    k = np.zeros((frames, 17, 3))
    for j, (x, y) in {0: (100, 50), 5: (85, 80), 6: (115, 80), 9: (80, wrist_y), 10: (120, wrist_y),
                      11: (90, 150), 12: (110, 150), 13: (90, 210), 14: (110, 210),
                      15: (90, 270), 16: (110, 270)}.items():
        k[:, j] = (x, y, 1.0)
    return k


def test_raising_hands_needs_a_full_second_and_hidden_person_has_no_cue() -> None:
    assert distress_cues(_person(20), 30, CFG) == ["raising hands"]
    assert distress_cues(_person(150), 30, CFG) == []
    assert distress_cues(_person(20, frames=15), 30, CFG) == []
    assert distress_cues(np.zeros((60, 17, 3)), 30, CFG) == []


def test_raising_hands_still_needs_only_one_second_and_crouching_is_off() -> None:
    assert distress_cues(_person(20, frames=30), 30, CFG) == ["raising hands"]
    assert distress_cues(_person(20), 30, CFG, {"raising hands": None}) == []


def test_posture_alone_is_potential_and_alerts_once() -> None:
    tracked = {"fps": 30.0, "num_frames": 300, "track_ids": ["7"], "tracks": [_person(20, 300)],
               "boxes": [[[70, 20, 130, 280]] * 300]}
    res = analyse(tracked)
    assert {w["level"] for w in res["windows"]} == {"Potential"}
    assert [(a["module"], a["cue"], a["track_id"]) for a in res["alerts"]] == [("Distress", "raising hands", "7")]


def test_a_fall_does_not_hide_violence_in_the_same_window() -> None:
    tracked = {"fps": 30.0, "num_frames": 150, "track_ids": ["1"], "tracks": [_person(150, 150)],
               "boxes": [[[70, 20, 130, 280]] * 150]}
    fall = {"threshold": -1.0, "model": _Always()}
    res = analyse(tracked, violence=lambda i: (0.999, None), fall_model=fall)
    assert sorted(a["module"] for a in res["alerts"]) == ["Distress", "Violence"]


class _Always:
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.tile([0.0, 1.0], (len(x), 1))

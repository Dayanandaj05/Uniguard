"""The height cue catches a front-view squat that the knee angle cannot."""

from __future__ import annotations

import numpy as np

from src.person.pose_rules import evaluate_track_pose, load_pose_rules_config


def _person(hip_y: float) -> np.ndarray:
    k = np.zeros((10, 17, 3))
    for joint, y in (((5, 6), hip_y - 80), ((11, 12), hip_y), ((13, 14), (hip_y + 300) / 2), ((15, 16), 300.0)):
        k[:, list(joint)] = (100.0, y, 1.0)
    return k


def test_low_hips_with_straight_2d_legs() -> None:
    cfg = {**load_pose_rules_config(), "crouch_height_ratio": 1.1}
    assert evaluate_track_pose(_person(140.0), fps=30, config=cfg).crouch.state == "no"  # standing
    assert evaluate_track_pose(_person(240.0), fps=30, config=cfg).crouch.state == "yes"  # squat
    off = {**cfg, "crouch_height_ratio": 0.0}
    assert evaluate_track_pose(_person(240.0), fps=30, config=off).crouch.state == "no"

"""Fall features on synthetic tracks."""

from __future__ import annotations

import numpy as np

from src.person.fall_classifier import FEATURES, track_features
from src.person.pose_rules import load_pose_rules_config


def _track(fall: bool) -> np.ndarray:
    k = np.zeros((60, 17, 3))
    for i in range(60):
        down = fall and i >= 30
        k[i, [5, 6]] = (60.0, 200.0, 1.0) if down else (100.0, 40.0, 1.0)
        k[i, [11, 12]] = (110.0, 200.0, 1.0) if down else (100.0, 90.0, 1.0)
        k[i, [15, 16]] = (190.0, 205.0, 1.0) if down else (100.0, 200.0, 1.0)
    return k


def test_fall_and_standing_differ_and_hidden_person_is_none() -> None:
    cfg = load_pose_rules_config()
    fell = dict(zip(FEATURES, track_features(_track(True), 30.0, cfg)))
    stood = dict(zip(FEATURES, track_features(_track(False), 30.0, cfg)))
    assert fell["max_drop_speed"] > 2 > stood["max_drop_speed"]
    assert fell["end_torso_angle"] > 80 > stood["end_torso_angle"]
    assert fell["end_hip_height"] < 0.5 < stood["end_hip_height"]
    assert track_features(np.zeros((60, 17, 3)), 30.0, cfg) is None

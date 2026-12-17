"""Suspect ranking and CATA thresholds on synthetic inputs."""

from __future__ import annotations

import numpy as np

from scripts.score_cata import thresholds
from src.fusion.suspect import rank_suspects


def test_moving_person_in_the_hot_area_ranks_first() -> None:
    def person(x: float, step: float):
        k = np.zeros((16, 17, 3))
        k[:, [9, 10, 15, 16], 0] = x + step * (np.arange(16) % 2)[:, None]
        k[:, [9, 10, 15, 16], 2] = 1
        return k

    tracked = {"track_ids": ["still", "moving", "cold"], "tracks": [person(10, 0), person(60, 8), person(150, 8)],
               "boxes": [[[x, 0, x + 40, 80]] * 16 for x in (0, 50, 140)]}
    cam = np.zeros((10, 20))
    cam[:, :10] = 1
    ranked = rank_suspects(tracked, 0, 16, np.arange(16), np.repeat(cam[None], 16, 0), (200, 100))
    assert [t for t, _ in ranked] == ["moving", "still", "cold"]


def test_critical_threshold_is_never_below_potential() -> None:
    labels = np.r_[np.zeros(100), np.ones(100)].astype(int)
    scores = np.r_[np.linspace(0, 0.4, 100), np.linspace(0.6, 1, 100)]
    t1, t2 = thresholds(labels, scores)
    assert 0.4 < t1 <= 0.6 and t2 >= t1

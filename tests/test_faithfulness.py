"""Deletion helpers, on synthetic arrays."""

from __future__ import annotations

import numpy as np

from scripts.faithfulness import drop_frames, grey, random_region, top_region


def test_dropped_frames_are_replaced_by_a_kept_neighbour() -> None:
    clip = np.arange(16, dtype=np.uint8)[:, None, None, None] * np.ones((1, 4, 4, 3), np.uint8)
    out = drop_frames(clip, np.array([0, 5]))
    assert out[0, 0, 0, 0] == 1 and out[5, 0, 0, 0] == 4 and out[6, 0, 0, 0] == 6


def test_both_masks_cover_about_a_fifth() -> None:
    cam = np.zeros((7, 7))
    cam[:2] = 1.0
    for mask in (top_region(cam, (100, 100)), random_region(np.random.default_rng(0), (100, 100))):
        assert 0.17 <= mask.mean() <= 0.23
    flat = top_region(np.zeros((7, 7)), (100, 100))
    assert flat.mean() <= 0.21
    assert grey(np.zeros((1, 100, 100, 3), np.uint8), [flat]).any()

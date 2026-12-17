"""Augmentation and the comparison metric, on synthetic arrays."""

from __future__ import annotations

import random

import numpy as np

from scripts.train_cata_v2 import DENSE, augment, jitter_picks, recall_at_budget


def test_jitter_picks_are_ordered_and_in_range() -> None:
    for seed in range(20):
        picks = jitter_picks(random.Random(seed))
        assert len(picks) == 16 and list(picks) == sorted(picks) and 0 <= picks[0] and picks[-1] < DENSE


def test_augment_returns_sixteen_uint8_frames() -> None:
    clip = np.random.default_rng(0).integers(0, 256, (DENSE, 224, 224, 3), dtype=np.uint8)
    out = augment(clip, random.Random(1))
    assert out.shape == (16, 224, 224, 3) and out.dtype == np.uint8


def test_recall_at_budget_keeps_normals_within_budget() -> None:
    normal = np.arange(100) / 100
    t, recall = recall_at_budget(np.array([0.5, 0.99]), normal)
    assert (normal >= t).mean() <= 0.05 and recall == 0.5

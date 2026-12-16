"""Tests for window sampling and fall-rule tuning on synthetic keypoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.preprocess_rwf import load_clip
from scripts.tune_fall_rule import load_clips, score, tune
from src.features.runtime import read_windows, sample_indices, window_bounds
from src.person.pose_rules import load_pose_rules_config


def test_window_bounds() -> None:
    assert window_bounds(100, 30) == [(0, 100)]
    assert window_bounds(300, 30) == [(0, 150), (75, 225), (150, 300)]
    assert window_bounds(320, 30)[-1] == (170, 320)


def test_read_windows_matches_preprocessing(tmp_path: Path) -> None:
    import cv2

    path = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    for i in range(40):
        out.write(np.full((64, 64, 3), i * 6, np.uint8))
    out.release()
    assert np.array_equal(read_windows(path, [(0, 40)])[0], load_clip(path))
    assert sample_indices(3)[-1] == 2 and len(sample_indices(3)) == 16


def _clip(label: int) -> dict:
    """A person standing still, or dropping to horizontal halfway through."""
    k = np.zeros((60, 17, 3))
    for t in range(60):
        fallen = bool(label) and t >= 30
        hip = (100.0, 300.0 if fallen else 200.0)
        shoulder = (200.0, 300.0) if fallen else (100.0, 100.0)
        k[t, [11, 12]] = (*hip, 1.0)
        k[t, [5, 6]] = (*shoulder, 1.0)
    return {"label": label, "fps": 30.0, "tracks": [k], "source": "x"}


def test_tune_keeps_starting_point_when_it_is_already_perfect() -> None:
    base = load_pose_rules_config()
    clips = [_clip(0), _clip(1)]
    assert score(clips, base)["f1"] == 1.0
    params, metrics = tune(clips, base)
    assert metrics["f1"] == 1.0
    assert params == {k: base[k] for k in params}


def test_refuses_test_directory(tmp_path: Path) -> None:
    (tmp_path / "test").mkdir()
    with pytest.raises(SystemExit):
        load_clips(tmp_path / "test")

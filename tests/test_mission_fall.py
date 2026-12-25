"""Splits and sampling of the video fall training (no model is loaded)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mission_fall_train as t  # noqa: E402


def rows() -> list[dict]:
    make = lambda d, v, label: {"dataset": d, "video": v, "label": label, "start": 0.0}
    return [make("le2i", "a", 1), make("mcfd", "b", 0), make("urfd", "c", 1), make("ofsyn", "d", 1),
            make("meva", "x.school.G328", 0), make("meva", "x.school.G341", 0), make("le2i", "e", 0)]


def test_a_fold_is_never_trained_on_and_check_cameras_are_always_scored() -> None:
    train, score = t.split(rows(), "lodo_full_le2i")
    assert score == [0, 5, 6] and train == [1, 2, 3, 4]
    assert t.split(rows(), "nosyn_crop_le2i")[0] == [1, 2, 4]
    assert t.split(rows(), "final_full") == ([0, 1, 2, 3, 4, 6], [5])


def test_half_of_the_draws_are_falls() -> None:
    data = rows()
    train, _ = t.split(data, "final_full")
    w = t.weights_for(data, train)
    assert np.isclose(w.sum(), 1) and np.isclose(sum(x for x, i in zip(w, train) if data[i]["label"]), 0.5)


def test_damage_keeps_sixteen_frames() -> None:
    frames = [np.full((224, 224, 3), 100, np.uint8) for _ in range(16)]
    for seed in range(20):
        t.random.seed(seed)
        out = t.damage(list(frames))
        assert len(out) == 16 and all(f.ndim == 3 for f in out)

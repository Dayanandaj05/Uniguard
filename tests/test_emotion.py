"""Face box and input shape for the emotion cue."""

from __future__ import annotations

import numpy as np

from src.experts.emotion import face_box, prepare


def test_small_or_hidden_faces_are_unknown() -> None:
    k = np.zeros((17, 3))
    assert face_box(k) is None
    k[:3] = [(100, 100, 1), (105, 95, 1), (95, 95, 1)]
    assert face_box(k) is None  # 18 px: too small
    k[:3] = [(100, 100, 1), (130, 80, 1), (70, 80, 1)]
    x1, y1, x2, y2 = face_box(k)
    assert x2 - x1 >= 100 and y1 >= 0
    assert prepare(np.zeros((60, 50, 3), np.uint8)).shape == (3, 96, 96)

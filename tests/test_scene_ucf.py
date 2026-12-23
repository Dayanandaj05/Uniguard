"""The whole-recording model refuses recordings too short to judge (no model weights needed)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.experts.scene_ucf import SceneModel


def test_a_recording_shorter_than_one_window_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "short.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64))
    for _ in range(10):
        out.write(np.zeros((64, 64, 3), np.uint8))
    out.release()
    with pytest.raises(ValueError, match="shorter than 5 seconds"):
        SceneModel.review(None, path)

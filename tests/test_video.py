"""MPEG streams have no frame index: count and seek must still be right."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.common.video import frame_count, seek


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg makes the test files")
@pytest.mark.parametrize("name", ["a.mpg", "a.mp4"])
def test_count_and_seek(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    # brightness rises with time, so a frame's brightness says which frame it is
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=160x120:r=25:d=6",
                    "-vf", "geq=lum='16+N':cb=128:cr=128", "-q:v", "2", str(path)], check=True)
    assert frame_count(path) == 150
    cap = cv2.VideoCapture(str(path))
    seek(cap, path, 100)
    at_100 = float(np.mean(cap.read()[1]))
    cap.release()
    cap = cv2.VideoCapture(str(path))
    levels = [float(np.mean(cap.read()[1])) for _ in range(150)]
    assert int(np.argmin(np.abs(np.array(levels) - at_100))) == 100

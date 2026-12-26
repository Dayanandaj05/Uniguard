"""Frame counting and seeking that also work for MPEG streams.

MPEG program and transport streams carry no frame index: OpenCV reports a wrong length (18 frames for a video of 1,645)
and seeks to the wrong place. For those files frames are counted and stepped through; every other file is untouched.
"""
from __future__ import annotations

from pathlib import Path

import cv2

UNINDEXED = {".mpg", ".mpeg", ".vob", ".ts", ".m2ts"}


def indexed(path: str | Path) -> bool:
    """True if the container's own frame count and seeking can be used."""
    return Path(path).suffix.lower() not in UNINDEXED


def frame_count(path: str | Path) -> int:
    """Number of frames in a video."""
    cap = cv2.VideoCapture(str(path))
    try:
        if indexed(path):
            return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        n = 0
        while cap.grab():
            n += 1
        return n
    finally:
        cap.release()


def seek(cap: cv2.VideoCapture, path: str | Path, frame: int) -> None:
    """Move a freshly opened capture so that the next read returns `frame`."""
    if indexed(path):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        return
    for _ in range(frame):
        if not cap.grab():
            return

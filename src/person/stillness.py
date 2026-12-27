"""How much a person moves, measured in the picture inside their box, not from body points.

Body points jump about or vanish when somebody lies on the floor. A small grey copy of the picture, compared with the
same place a moment earlier, still shows whether anything moves.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

LAG_S, WIDTH = 0.4, 320  # how far back the picture is compared; width of the grey copy
LEVEL = 12  # grey levels (of 255) that count as a change; camera noise stays below this after shrinking


def small_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (WIDTH, max(1, round(gray.shape[0] * WIDTH / gray.shape[1]))), interpolation=cv2.INTER_AREA)


def changed_share(now: np.ndarray, before: np.ndarray, box: "np.ndarray | list[float]", scale: float) -> float | None:
    """Share (0 to 1) of the box whose brightness changed. `scale`: grey copy over original size."""
    x0, y0, x1, y1 = (int(round(float(v) * scale)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(now.shape[1], x1), min(now.shape[0], y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    a, b = now[y0:y1, x0:x1].astype(np.int16), before[y0:y1, x0:x1].astype(np.int16)
    a, b = a - int(np.median(a)), b - int(np.median(b))  # a lamp or the camera's exposure changes everything at once
    return float((np.abs(a - b) > LEVEL).mean())


class PictureMemory:
    """The last LAG_S seconds of small grey pictures."""

    def __init__(self) -> None:
        self.past: deque[tuple[float, np.ndarray]] = deque()

    def add(self, t: float, frame: np.ndarray) -> "tuple[np.ndarray, np.ndarray, float] | None":
        """(this picture, the one LAG_S before, scale), or None while there is nothing old enough to compare with."""
        now = small_gray(frame)
        self.past.append((t, now))
        while len(self.past) > 2 and self.past[1][0] <= t - LAG_S + 1e-6:
            self.past.popleft()
        before, old = self.past[0]
        if t - before < 0.75 * LAG_S or old.shape != now.shape:
            return None
        return now, old, now.shape[1] / frame.shape[1]

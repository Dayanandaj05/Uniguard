"""Is the picture usable? Detects a frozen feed and a black one from small grey copies of the frames."""
from __future__ import annotations

from typing import Mapping

import cv2
import numpy as np


class PictureHealth:
    """Feed it every frame; `problem` is "frozen", "black" or None."""

    def __init__(self, cfg: Mapping[str, float]) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._previous: np.ndarray | None = None
        self._still_since: float | None = None
        self._dark_since: float | None = None
        self.problem: str | None = None

    def update(self, frame: np.ndarray, ts: float) -> str | None:
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        dark = float(small.mean()) < self.cfg["black_level"]
        still = self._previous is not None and float(np.abs(small - self._previous).mean()) < self.cfg["frozen_diff"]
        self._previous = small
        self._dark_since = (ts if self._dark_since is None else self._dark_since) if dark else None
        self._still_since = (ts if self._still_since is None else self._still_since) if still else None
        if self._dark_since is not None and ts - self._dark_since >= self.cfg["black_after_s"]:
            self.problem = "black"
        elif self._still_since is not None and ts - self._still_since >= self.cfg["frozen_after_s"]:
            self.problem = "frozen"
        else:
            self.problem = None
        return self.problem

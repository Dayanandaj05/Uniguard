"""People a detector cannot see: moving regions against the learned empty scene of a fixed camera.

COCO-trained detectors miss most people seen small and from above (8 to 22% found on CAVIAR's lobby). For zone
rules all that is needed is "somebody is standing here", which a change from the background gives. The background
is not updated under a mover, so a person who stands still stays visible. This cannot tell a person from another
large moving thing, so it is a per-camera choice.
"""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

WIDTH = 384


class Movers:
    def __init__(self, min_area: float = 0.003, max_area: float = 0.2, diff: int = 42, adapt_s: float = 20.0,
                 absorb_s: float = 300.0, keep_s: float = 2.0, warmup_s: float = 2.0, travel: float = 0.0) -> None:
        self.min_area, self.max_area, self.diff = min_area, max_area, diff  # areas: fractions of the picture
        self.adapt_s, self.absorb_s, self.keep_s, self.warmup_s = adapt_s, absorb_s, keep_s, warmup_s
        self.travel = travel  # a region is a person only once it has moved this many of its own sizes
        self.born: dict[str, tuple[float, float]] = {}
        self.moved: set[str] = set()
        self.ref: np.ndarray | None = None
        self.start = self.last = 0.0
        self.tracks: dict[str, tuple[tuple[float, float, float, float], float]] = {}  # id: (box, last seen)
        self.next_id = 1

    def _blobs(self, t: float, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        scale = WIDTH / frame.shape[1]
        grey = cv2.cvtColor(cv2.resize(frame, (WIDTH, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        grey = cv2.GaussianBlur(grey, (5, 5), 0).astype(np.float32)
        if self.ref is None or self.ref.shape != grey.shape:
            self.ref, self.start, self.last = grey.copy(), t, t
            return []
        dt, self.last = min(max(t - self.last, 0.0), 1.0), t
        delta = grey - self.ref
        delta -= float(np.median(delta))  # a light change moves everything at once
        mask = (np.abs(delta) > self.diff).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        rate = np.where(mask > 0, dt / self.absorb_s, dt / self.adapt_s)
        if t - self.start < self.warmup_s:
            rate = np.full(grey.shape, 0.2)
        self.ref += np.minimum(rate, 1.0).astype(np.float32) * (grey - self.ref)
        if t - self.start < self.warmup_s:
            return []
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        area = mask.size
        return [(x / scale, y / scale, (x + w) / scale, (y + h) / scale)
                for x, y, w, h, size in (map(int, s) for s in stats[1:n])
                if self.min_area * area <= size <= self.max_area * area]

    def step(self, t: float, frame: np.ndarray, seen: Iterable[tuple]) -> dict[str, tuple]:
        """Movers not already covered by a detector box (`seen`), each with an ID that follows it."""
        seen = list(seen)
        boxes = [b for b in self._blobs(t, frame) if not any(_covers(a, b) for a in seen)]
        free = {k: v for k, v in self.tracks.items() if t - v[1] <= self.keep_s}
        out: dict[str, tuple] = {}
        for box in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            size = max(box[2] - box[0], box[3] - box[1])
            near = sorted((((cx - (b[0] + b[2]) / 2) ** 2 + (cy - (b[1] + b[3]) / 2) ** 2) ** 0.5, k)
                          for k, (b, _) in free.items())
            if near and near[0][0] <= 0.8 * size:
                key = near[0][1]
                del free[key]
            else:
                key, self.next_id = f"m{self.next_id}", self.next_id + 1
            self.tracks[key] = (box, t)
            start = self.born.setdefault(key, (cx, cy))
            # a patch of light or the ghost of somebody who was there at the start never goes anywhere
            if key in self.moved or ((cx - start[0]) ** 2 + (cy - start[1]) ** 2) ** 0.5 >= self.travel * size:
                self.moved.add(key)
                out[key] = box
        self.tracks = {k: v for k, v in self.tracks.items() if t - v[1] <= self.keep_s}
        self.born = {k: v for k, v in self.born.items() if k in self.tracks}
        self.moved &= set(self.tracks)
        return out


def _covers(a: tuple, b: tuple) -> bool:
    """Do the two boxes describe the same thing (either one mostly inside the other)?"""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smallest = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return smallest > 0 and w * h / smallest > 0.4

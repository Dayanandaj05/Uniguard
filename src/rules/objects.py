"""Objects left behind and objects removed, from a fixed camera.

The camera keeps a reference picture of the empty scene. Pixels that differ from it, are not covered by a person,
and stay different for long enough form a region. Whether something appeared or disappeared is decided by where
the outline is: a new object draws edges in the current picture, a removed one in the reference picture.
"""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from src.rules.people import Event

WIDTH = 384  # work size: small enough to be cheap, large enough for a bag seen from a ceiling camera


class StaticObjects:
    def __init__(self, left_s: float | None, removed_s: float | None, warmup_s: float = 4.0,
                 min_area: float = 0.0004, max_area: float = 0.08, diff: int = 32, adapt_s: float = 120.0,
                 clear: float = 2.5, compact: float = 0.0, is_person=None) -> None:
        self.left_s, self.removed_s, self.warmup_s = left_s, removed_s, warmup_s
        self.min_area, self.max_area = min_area, max_area  # fractions of the picture
        self.diff, self.adapt_s = diff, adapt_s
        self.clear = clear  # "unattended": nobody within this many object sizes of it, in the last seconds
        self.compact = compact  # the region must fill this much of its box and not be a thin strip (doors are)
        self.is_person = is_person  # (frame, box in frame pixels) -> bool: a closer look before alerting
        self.not_objects: list[tuple[tuple, float]] = []  # (box, time) found to be a person
        self.ref: np.ndarray | None = None  # float32 colour reference
        self.age: np.ndarray | None = None  # seconds each pixel has been different
        self.near: np.ndarray | None = None  # seconds since a person was on the pixel
        self.start: float | None = None
        self.last = 0.0
        self.reported: list[tuple[int, int, int, int]] = []

    def reset(self) -> None:
        self.ref = self.age = self.near = self.start = None
        self.reported = []
        self.not_objects = []

    def step(self, t: float, frame: np.ndarray, boxes: Iterable[tuple]) -> list[Event]:
        """`frame` BGR; `boxes` of the people on it, in its pixels."""
        scale = WIDTH / frame.shape[1]
        image = cv2.resize(frame, (WIDTH, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        image = cv2.GaussianBlur(image, (3, 3), 0).astype(np.float32)
        person = np.zeros(image.shape[:2], bool)
        for x0, y0, x1, y1 in boxes:
            pad = 0.1 * max(x1 - x0, y1 - y0)
            person[max(0, int((y0 - pad) * scale)):int((y1 + pad) * scale) + 1,
                   max(0, int((x0 - pad) * scale)):int((x1 + pad) * scale) + 1] = True
        if self.ref is None or self.ref.shape != image.shape:
            self.reset()
            self.ref, self.start = image.copy(), t
            size = image.shape[:2]
            self.age, self.near, self.last = np.zeros(size, np.float32), np.full(size, 1e3, np.float32), t
            return []
        dt = min(max(t - self.last, 0.0), 1.0)
        self.last = t
        if t - self.start < self.warmup_s:  # learn the scene, around whoever is in it
            self.ref[~person] += 0.2 * (image - self.ref)[~person]
            return []
        # a light change shifts the whole picture: compare after removing the common shift of each colour
        delta = image - self.ref
        shift = np.median(delta[~person][::7], axis=0) if (~person).any() else 0.0
        # colour, not brightness: a yellow bag on a blue floor can be exactly as bright as the floor
        changed = np.abs(delta - shift).max(axis=2) > self.diff
        self.age[changed & ~person] += dt
        self.age[~changed & ~person] = np.maximum(self.age[~changed & ~person] - 2 * dt, 0)
        self.near += dt
        self.near[person] = 0.0
        quiet = ~changed & ~person  # follow slow light changes, never absorbing a candidate
        self.ref[quiet] += min(dt / self.adapt_s, 1.0) * delta[quiet]
        return self._regions(t, image, scale, frame)

    def _regions(self, t: float, image: np.ndarray, scale: float, frame: np.ndarray) -> list[Event]:
        limits = [s for s in (self.left_s, self.removed_s) if s is not None]
        if not limits:
            return []
        mask = (self.age >= min(limits)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        events, area = [], mask.size
        live = []
        for i in range(1, n):
            x, y, w, h, size = (int(v) for v in stats[i])
            if not self.min_area * area <= size <= self.max_area * area:
                continue
            region = labels == i
            if np.median(self.near[region]) < 2.0:
                continue  # somebody is still standing by it
            box = (x, y, x + w, y + h)
            live.append(box)
            if self.compact and (size < self.compact * w * h or max(w, h) > 3 * min(w, h)):
                continue
            if self.clear:
                pad = int(self.clear * max(w, h))
                around = self.near[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
                if float(around.min()) < 3.0:
                    continue  # its owner, or somebody, is still beside it
            if any(_overlap(box, r) > 0.3 for r in self.reported):
                continue
            kind = "left" if self._appeared(region, image) else "removed"
            limit = self.left_s if kind == "left" else self.removed_s
            if limit is None or float(np.median(self.age[region & (mask > 0)])) < limit:
                continue
            if self.is_person is not None:
                if any(_overlap(box, b) > 0.3 and t - when < 5.0 for b, when in self.not_objects):
                    continue
                if self.is_person(frame, tuple(v / scale for v in box)):
                    self.not_objects = [(b, w) for b, w in self.not_objects if t - w < 5.0] + [(box, t)]
                    continue
            self.reported.append(box)
            what = "An unattended object has appeared" if kind == "left" else "Something that was there has gone"
            events.append(Event(kind, "", "", t, f"{what} and stayed so for {limit:.0f} s",
                                tuple(v / scale for v in box)))
        # forget regions that returned to normal, so the same place can alert again
        self.reported = [r for r in self.reported if float((self.age[r[1]:r[3], r[0]:r[2]] > 1.0).mean()) > 0.15
                         or any(_overlap(r, b) > 0.3 for b in live)]
        return events

    def _appeared(self, region: np.ndarray, image: np.ndarray) -> bool:
        """True if the region's outline is stronger in the current picture than in the reference."""
        m = region.astype(np.uint8)
        outline = (cv2.dilate(m, np.ones((5, 5), np.uint8)) - cv2.erode(m, np.ones((5, 5), np.uint8))).astype(bool)

        def edges(img: np.ndarray) -> float:
            gx, gy = cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1)
            return float(np.hypot(gx, gy).max(axis=2)[outline].mean())

        return edges(image) >= edges(self.ref)


def _overlap(a: tuple, b: tuple) -> float:
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    smallest = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smallest if smallest else 0.0

"""Several people who suddenly start to run (docs/build/DISTRESS_SPRINT.md, sign 4).

Speed is measured in body heights a second, so that it means the same near the camera and far away. One runner is no
sign: it takes at least `people` persons, at least `share` of everybody in view, who were not running a few seconds before.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class CrowdSettings:
    on: bool = True
    seconds: float = 1.0  # how long the running must last
    fast: float = 1.5  # body heights a second: a brisk walk is about 0.9
    people: int = 3
    share: float = 0.5  # of the people whose speed is known
    calm_share: float = 0.25  # at most this share was running before
    calm_from_s: float = 6.0  # "before" is the stretch from this long ago ...
    calm_to_s: float = 2.0  # ... to this long ago
    look_s: float = 0.8  # speed is the distance covered over this time


class SuddenRunning:
    """Feed it every tracked frame; `step` returns a report while several people have started to run."""

    def __init__(self, cfg: CrowdSettings | None = None) -> None:
        self.cfg = cfg or CrowdSettings()
        self.paths: dict[str, deque] = {}  # id -> (t, x of the middle, y of the feet, height)
        self.past: deque[tuple[float, int, int]] = deque()  # (t, people with a known speed, how many run)
        self.since: float | None = None
        self.last = 0.0

    def speeds(self, t: float) -> dict[str, float]:
        out = {}
        for tid, path in self.paths.items():
            if path[-1][0] < t - 1e-6 or path[-1][0] - path[0][0] < 0.75 * self.cfg.look_s:
                continue
            _, x, y, h = np.array(path).T
            third = max(1, len(x) // 3)  # the mean of the first and the last third: a jumping box is not a movement
            took = np.mean([p[0] for p in list(path)[-third:]]) - np.mean([p[0] for p in list(path)[:third]])
            gone = np.hypot(x[-third:].mean() - x[:third].mean(), y[-third:].mean() - y[:third].mean())
            out[tid] = float(gone / max(np.median(h), 1.0) / max(took, 1e-6))
        return out

    def step(self, t: float, people: Mapping[str, tuple[Any, Any]]) -> dict[str, Any] | None:
        cfg = self.cfg
        for tid, (box, _) in people.items():
            self.paths.setdefault(tid, deque()).append((t, (box[0] + box[2]) / 2, box[3], box[3] - box[1]))
        for tid in list(self.paths):
            path = self.paths[tid]
            while path and path[0][0] < t - cfg.look_s:
                path.popleft()
            if not path:
                del self.paths[tid]
        if not cfg.on:
            return None
        speeds = self.speeds(t)
        runners = [i for i, v in speeds.items() if v >= cfg.fast]
        self.past.append((t, len(speeds), len(runners)))
        while self.past[0][0] < t - cfg.calm_from_s - 5.0:
            self.past.popleft()
        running = len(runners) >= cfg.people and len(runners) >= cfg.share * len(speeds)
        if not running:
            if self.since is not None and t - self.last > 0.5:
                self.since = None
            return None
        if self.since is None:
            before = [(n, r) for at, n, r in self.past if t - cfg.calm_from_s <= at <= t - cfg.calm_to_s]
            known, ran = sum(n for n, _ in before), sum(r for _, r in before)
            if not before or known < 2 * len(before) or ran > cfg.calm_share * known:
                return None  # nobody was there to see, or they were running all along
            self.since = t
        self.last = t
        if t - self.since < cfg.seconds:
            return None
        return {"people": runners, "seconds": t - self.since, "at": t,
                "reason": f"{len(runners)} of {len(speeds)} people suddenly started to run"}

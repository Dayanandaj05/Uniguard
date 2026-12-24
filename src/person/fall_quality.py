"""Two checks before a track may count as a fall: is the person seen well enough, and did they go down over time?"""
from __future__ import annotations

import numpy as np

MIN_PRESENT, MIN_JOINTS, MIN_SIZE_PX = 0.5, 9, 64.0
UPRIGHT_DEG, DROP_TORSOS, DROP_SECONDS, LOW_TORSOS, LOW_SECONDS = 40.0, 0.5, 1.5, 0.4, 0.3


def usable(window: np.ndarray, conf: float) -> bool:
    """One person's keypoints (T, 17, 3): present enough, with enough joints and pixels to be judged."""
    seen = window[..., 2] >= conf
    present = seen.any(1)
    if not len(window) or present.mean() < MIN_PRESENT:
        return False
    # the longer side of the box, not its height: a person lying down is wide and low, not small
    sizes = [np.ptp(f[v, :2], axis=0).max() for f, v in zip(window, seen) if v.sum() >= 2]
    return bool(sizes and np.median(seen.sum(1)[present]) >= MIN_JOINTS and np.median(sizes) >= MIN_SIZE_PX)


def confirmed_over_time(window: np.ndarray, fps: float, conf: float) -> bool:
    """Upright, then the hips drop fast, then they stay low for a moment.

    Distances are in torso lengths (shoulders to hips), so they do not depend on the picture size.
    """
    both = (window[..., 2] >= conf)[:, [5, 6, 11, 12]]
    ok = (both[:, 0] | both[:, 1]) & (both[:, 2] | both[:, 3])  # a shoulder and a hip in view
    frames = np.flatnonzero(ok)
    if len(frames) < 2:
        return False

    def mid(a: int, b: int) -> np.ndarray:
        pair = window[ok][:, [a, b]]
        weight = (pair[..., 2] >= conf)[..., None]
        return (pair[..., :2] * weight).sum(1) / weight.sum(1)

    shoulders, hips = mid(5, 6), mid(11, 12)
    spine = shoulders - hips
    torso = float(np.percentile(np.linalg.norm(spine, axis=1), 75)) or 1.0
    angle = np.degrees(np.arctan2(np.abs(spine[:, 0]), -spine[:, 1]))  # 0 upright
    y, t = hips[:, 1] / torso, frames / fps
    for i in np.flatnonzero(angle < UPRIGHT_DEG):
        for j in np.flatnonzero((t > t[i]) & (t <= t[i] + DROP_SECONDS) & (y >= y[i] + DROP_TORSOS)):
            after = t >= t[j]
            if t[after][-1] - t[j] >= LOW_SECONDS and np.median(y[after]) >= y[i] + LOW_TORSOS:
                return True
    return False

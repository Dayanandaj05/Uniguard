"""Sliding windows and frame sampling (CONTEXT.md section 12)."""
from __future__ import annotations

import numpy as np


def window_bounds(n_frames: int, fps: float, window_s: float = 5.0, stride_s: float = 2.5) -> list[tuple[int, int]]:
    """[start, end) frame ranges. A video no longer than one window is a single window;
    otherwise the last window is aligned to the end so no frames are skipped."""
    size, stride = int(round(window_s * fps)), max(1, int(round(stride_s * fps)))
    if n_frames <= size:
        return [(0, n_frames)]
    starts = list(range(0, n_frames - size + 1, stride))
    if starts[-1] + size < n_frames:
        starts.append(n_frames - size)
    return [(s, s + size) for s in starts]


def sample_indices(n: int, k: int = 16) -> np.ndarray:
    """k uniformly spaced frame indices; short inputs repeat the last frame."""
    if n >= k:
        return np.linspace(0, n - 1, k).round().astype(int)
    return np.array(list(range(n)) + [n - 1] * (k - n))

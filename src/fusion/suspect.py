"""Which tracked people to tag in a violence alert: where the model looked, times how much they moved.

A heuristic. It has no labelled "who did it" data to be checked against.
"""
from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np

LIMBS = [9, 10, 15, 16]  # wrists and ankles


def rank_suspects(tracked: Mapping[str, Any], start: int, end: int, picks: np.ndarray, cams: np.ndarray,
                  size: tuple[int, int], min_frames: int = 8) -> list[tuple[str, float]]:
    """[(track id, score)] best first. `cams` are heatmaps for frame numbers `picks`; size is (w, h)."""
    heat = [cv2.resize(c.astype(np.float32), size) for c in cams]
    out = []
    for tid, kpts, boxes in zip(tracked["track_ids"], tracked["tracks"], tracked["boxes"]):
        seen = [i for i in range(start, end) if boxes[i] is not None]
        if len(seen) < min(min_frames, end - start):
            continue
        looked = []
        for i, cam in zip(picks, heat):
            box = boxes[int(i)]
            if box is None:
                continue
            x1, y1, x2, y2 = (max(0, int(v)) for v in box)
            area = cam[y1:y2, x1:x2]
            if area.size:
                looked.append(float(area.mean()))
        if not looked:
            continue
        moves = []
        for a, b in zip(seen, seen[1:]):
            if b - a != 1:
                continue
            k0, k1 = np.asarray(kpts[a]), np.asarray(kpts[b])
            ok = (k0[LIMBS, 2] >= 0.3) & (k1[LIMBS, 2] >= 0.3)
            if ok.any():
                h = max(1.0, boxes[b][3] - boxes[b][1])
                moves.append(float(np.linalg.norm(k1[LIMBS, :2] - k0[LIMBS, :2], axis=1)[ok].mean() / h))
        out.append((tid, float(np.mean(looked)) * (0.01 + float(np.mean(moves or [0.0])))))
    return sorted(out, key=lambda x: -x[1])

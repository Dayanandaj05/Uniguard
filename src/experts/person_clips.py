"""Per-person crop sequences (paper 3): 16 crops of one tracked person, 0.2 s apart."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

CROPS, STEP_SECONDS, SIZE = 16, 0.2, 224
Box = Sequence[float]


def iou(a: Box, b: Box) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def link(detections: Sequence[Sequence[Box]], keep: int = 3, min_iou: float = 0.2) -> list[list[Box | None]]:
    """Greedy IoU linking of per-frame boxes; the `keep` longest tracks, one entry per frame."""
    tracks: list[list[Box | None]] = []
    last: list[Box] = []
    for t, boxes in enumerate(detections):
        for tr in tracks:
            tr.append(None)
        free = list(range(len(last)))
        for box in boxes:
            best = max(free, key=lambda i: iou(last[i], box), default=None)
            if best is not None and iou(last[best], box) >= min_iou:
                free.remove(best)
                tracks[best][t] = box
                last[best] = box
            else:
                tracks.append([None] * t + [box])
                last.append(box)
    tracks.sort(key=lambda tr: -sum(b is not None for b in tr))
    return [tr for tr in tracks[:keep] if sum(b is not None for b in tr) >= len(detections) // 2]


def crops(frames: Sequence[np.ndarray], boxes: Sequence[Box | None], pad: float = 0.15) -> np.ndarray:
    """[16, 224, 224, 3] RGB crops; a frame with no box reuses the nearest box."""
    have = [i for i, b in enumerate(boxes) if b is not None]
    if not have:
        raise ValueError("track has no boxes")
    out = []
    for i, frame in enumerate(frames):
        b = boxes[min(have, key=lambda j: abs(j - i))]
        dx, dy = (b[2] - b[0]) * pad, (b[3] - b[1]) * pad
        h, w = frame.shape[:2]
        x1, y1 = max(0, int(b[0] - dx)), max(0, int(b[1] - dy))
        x2, y2 = min(w, max(x1 + 2, int(b[2] + dx))), min(h, max(y1 + 2, int(b[3] + dy)))
        out.append(cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (SIZE, SIZE)), cv2.COLOR_BGR2RGB))
    return np.stack(out)

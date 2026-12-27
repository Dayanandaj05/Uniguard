"""Fall score from two fine-tuned VideoMAE models: the whole picture and a crop around the people.

Trained by scripts/mission_fall_train.py on the windows of scripts/mission_fall_windows.py; the preparation here repeats
that (16 frames, long side 320, JPEG 85, then 224). The default since 27 Dec by Daya's choice, not by rule S4-V (EXPERIMENTS.md S10-F).
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import ContextManager, Sequence

import cv2
import numpy as np
import torch

from src.features.windows import sample_indices

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
SIDE, CROP_SCALE = 320, 1.6


def people_box(boxes: np.ndarray, height: int, width: int) -> tuple[int, int, int, int] | None:
    """A square around everybody seen in the window, CROP_SCALE times their extent. None: nobody was seen."""
    boxes = boxes[np.isfinite(boxes).all(1)] if len(boxes) else boxes
    if not len(boxes):
        return None
    x0, y0, x1, y1 = *boxes[:, :2].min(0), *boxes[:, 2:].max(0)
    half = max(x1 - x0, y1 - y0) * CROP_SCALE / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return max(0, int(cx - half)), max(0, int(cy - half)), min(width, int(cx + half)), min(height, int(cy + half))


def _shrink(frame: np.ndarray, side: int) -> np.ndarray:
    scale = min(1.0, side / max(frame.shape[:2]))
    if scale == 1.0:
        return frame
    return cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
                      interpolation=cv2.INTER_AREA)


def prepare(frames: Sequence[np.ndarray]) -> np.ndarray:
    """(16, 3, 224, 224) from 16 BGR frames, as the training job made them."""
    jpg = [cv2.imencode(".jpg", _shrink(f, SIDE), [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for f in frames]
    x = np.stack([cv2.resize(cv2.imdecode(b, 1), (224, 224)) for b in jpg])[..., ::-1].astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32)


class VideoFall:
    """Probability that a window holds a fall: the mean of the two views' log-odds."""

    def __init__(self, full: str | Path, crop: str | Path, device: str) -> None:
        from transformers import VideoMAEForVideoClassification

        self.device = device
        self.models = [VideoMAEForVideoClassification.from_pretrained(d).float().to(device).eval() for d in (full, crop)]

    def __call__(self, frames: Sequence[np.ndarray], boxes: np.ndarray, gpu: ContextManager | None = None) -> float:
        """`frames`: every BGR frame of the window; `boxes`: (N, 4) person boxes seen anywhere in it.
        `gpu`: a lock taken for each view separately, so that tracking gets its turn in between."""
        clip = [_shrink(frames[i], 960) for i in sample_indices(len(frames))]
        scale = clip[0].shape[1] / frames[0].shape[1]
        box = people_box(np.asarray(boxes, dtype=np.float64).reshape(-1, 4) * scale, *clip[0].shape[:2])
        views = [clip, clip if box is None else [f[box[1]:box[3], box[0]:box[2]] for f in clip]]
        logits = []
        for model, view in zip(self.models, views):
            ready = torch.from_numpy(prepare(view))[None]
            with gpu or nullcontext(), torch.no_grad():
                out = model(pixel_values=ready.to(self.device)).logits[0].float().cpu()
            logits.append(float(out[1] - out[0]))
        return float(1.0 / (1.0 + np.exp(-np.mean(logits))))

"""Face-emotion cue (P2's idea), informational only: it never raises an alert.

The face is located from the pose keypoints (nose, eyes, ears), so no extra detector is needed.
A face that is missing or too small gives None ("unknown"), never "calm".
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torchvision

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NEGATIVE = ("angry", "fear", "sad")  # the three P2 keeps
WEIGHTS = Path("weights/emotion_mobilenetv2.pt")
MIN_SIDE = 32


def face_box(keypoints: np.ndarray, conf_min: float = 0.3) -> tuple[int, int, int, int] | None:
    """Square around the head from COCO keypoints 0-4 of one frame (17, 3), or None if too small."""
    head = keypoints[:5]
    seen = head[head[:, 2] >= conf_min]
    if len(seen) < 3:
        return None
    centre = seen[:, :2].mean(0)
    side = 1.8 * float(np.ptp(seen[:, 0]).clip(min=np.ptp(seen[:, 1])))
    if side < MIN_SIDE:
        return None
    x1, y1 = (centre - side / 2).astype(int)
    return max(0, int(x1)), max(0, int(y1)), int(x1 + side), int(y1 + side)


def build_model() -> torch.nn.Module:
    model = torchvision.models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Linear(model.last_channel, len(CLASSES))
    return model


def prepare(face_bgr: np.ndarray) -> torch.Tensor:
    """Grayscale, 48x48 as in FER-2013, then upscaled to 96x96 with 3 equal channels in -1..1."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY) if face_bgr.ndim == 3 else face_bgr
    img = cv2.resize(cv2.resize(gray, (48, 48)), (96, 96)).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(img)[None].repeat(3, 1, 1)


class EmotionCue:
    def __init__(self, weights: Path = WEIGHTS, device: str = "cpu") -> None:
        model = build_model()
        model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model, self.device = model.float().to(device).eval(), device

    @torch.no_grad()
    def negative_probability(self, frame_bgr: np.ndarray, keypoints: np.ndarray) -> float | None:
        """P(angry or fear or sad) for one person in one frame, or None."""
        box = face_box(keypoints)
        if box is None:
            return None
        face = frame_bgr[box[1]:box[3], box[0]:box[2]]
        if face.size == 0:
            return None
        p = self.model(prepare(face)[None].to(self.device)).softmax(-1)[0]
        return float(sum(p[CLASSES.index(c)] for c in NEGATIVE))

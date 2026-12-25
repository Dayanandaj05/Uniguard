"""Is the thing that stayed still really a person? Look again, closer, before calling it an object.

At picture size the detector misses distant or half-hidden people, and somebody who stands still then looks like
something that was put down. The same detector on an enlarged crop usually finds them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class PersonCheck:
    def __init__(self, device: str = "mps", conf: float = 0.15) -> None:
        self.device, self.conf, self.model = device, conf, None

    def __call__(self, frame: np.ndarray, box: tuple) -> bool:
        """True if a person found near `box` (frame pixels) covers a good part of it."""
        if self.model is None:
            import torch
            from ultralytics import YOLO

            weights = ROOT / "weights/yolov8s.pt"
            self.model = YOLO(str(weights if weights.is_file() else ROOT / "weights/yolov8n.pt"))
            if self.device == "mps" and not torch.backends.mps.is_available():
                self.device = "cpu"
        x0, y0, x1, y1 = box
        side = max(4 * max(x1 - x0, y1 - y0), 160.0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left, top = max(int(cx - side / 2), 0), max(int(cy - side / 2), 0)
        crop = frame[top:int(cy + side / 2), left:int(cx + side / 2)]
        if crop.size == 0:
            return False
        found = self.model.predict(crop, classes=[0], conf=self.conf, imgsz=640, device=self.device, verbose=False)[0]
        area = max((x1 - x0) * (y1 - y0), 1.0)
        for px0, py0, px1, py1 in found.boxes.xyxy.cpu().numpy() + [left, top, left, top]:
            inter = max(0.0, min(x1, px1) - max(x0, px0)) * max(0.0, min(y1, py1) - max(y0, py0))
            if inter / area > 0.3:
                return True
        return False

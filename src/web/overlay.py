"""The live picture with what the system sees drawn on it: thin boxes, small ID labels and optional layers."""
from __future__ import annotations

from typing import Mapping, Sequence

import cv2
import numpy as np

from src.xai.render import COLOURS, EDGES

PLAIN = (225, 225, 225)
MARK = (0, 157, 230)  # amber (BGR), the colour of the alert panel


def face_box(keypoints: np.ndarray, box: Sequence[float], conf: float = 0.3) -> tuple[int, int, int, int]:
    """Region of the head, estimated from pose points (nose, eyes, ears). No face is detected or recognised.

    With no head point visible, the top of the person's box is used, so a face is not left uncovered.
    """
    x1, y1, x2, y2 = box
    head = keypoints[:5][keypoints[:5, 2] >= conf]
    shoulders = keypoints[[5, 6]][keypoints[[5, 6], 2] >= conf]
    width = x2 - x1
    if len(head):
        cx, cy = head[:, 0].mean(), head[:, 1].mean()
        span = np.ptp(head[:, 0]) if len(head) > 1 else 0.0
        shoulder = np.ptp(shoulders[:, 0]) if len(shoulders) > 1 else 0.0
        half = max(span * 0.9, shoulder * 0.35, width * 0.12, 8.0)
        return int(cx - half), int(cy - half * 1.3), int(cx + half), int(cy + half * 1.3)
    return int(x1 + width * 0.2), int(y1), int(x2 - width * 0.2), int(y1 + (y2 - y1) * 0.22)


def blur(frame: np.ndarray, region: tuple[int, int, int, int]) -> None:
    """Pixelate a region in place (cannot be undone from the picture)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, region[0]), max(0, region[1]), min(w, region[2]), min(h, region[3])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    small = cv2.resize(frame[y1:y2, x1:x2], (6, 6), interpolation=cv2.INTER_AREA)
    frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def draw(frame: np.ndarray, people: Mapping[str, tuple], flagged: Mapping[str, str], skeleton: bool = False,
         faces: bool = False, heat: np.ndarray | None = None, conf: float = 0.3, boxes: bool = True,
         marks: Mapping[str, Sequence[int]] | None = None) -> np.ndarray:
    """A copy of `frame` with the overlays. `flagged` maps a track id to the level it is named in."""
    img = frame.copy()
    if faces:  # first, so that nothing drawn later is blurred
        for box, keypoints in people.values():
            blur(img, face_box(keypoints, box, conf))
    if heat is not None:
        hm = cv2.resize(heat.astype(np.float32), (img.shape[1], img.shape[0]))
        colour = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = 0.45 * hm[..., None]
        img = (img * (1 - alpha) + colour * alpha).astype(np.uint8)
    size = max(0.6, img.shape[1] / 1600)
    for tid, (box, keypoints) in people.items():
        level = flagged.get(tid)
        colour = COLOURS[level] if level else PLAIN
        x1, y1, x2, y2 = (int(v) for v in box)
        if boxes:  # a thin box with the person's number in a filled tab, red or amber when named in an alert
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2 if level else 1, cv2.LINE_AA)
            label = str(tid)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
            top = max(th + 8, y1)
            cv2.rectangle(img, (x1, top - th - 8), (x1 + tw + 12, top), colour, -1)
            ink = (255, 255, 255) if level == "Critical" else (26, 29, 24)
            cv2.putText(img, label, (x1 + 6, top - 4), cv2.FONT_HERSHEY_SIMPLEX, size, ink, 1, cv2.LINE_AA)
        points = set((marks or {}).get(tid, ()))
        if points:  # the body points the sign was read from, amber, with the lines between them
            radius = max(3, img.shape[1] // 280)
            for a, b in EDGES:
                if a in points and b in points and keypoints[a, 2] >= conf and keypoints[b, 2] >= conf:
                    cv2.line(img, (int(keypoints[a, 0]), int(keypoints[a, 1])), (int(keypoints[b, 0]), int(keypoints[b, 1])),
                             MARK, max(2, radius // 2), cv2.LINE_AA)
            for p in points:
                if keypoints[p, 2] >= conf:
                    cv2.circle(img, (int(keypoints[p, 0]), int(keypoints[p, 1])), radius, MARK, -1, cv2.LINE_AA)
        if skeleton:
            for a, b in EDGES:
                if keypoints[a, 2] >= conf and keypoints[b, 2] >= conf:
                    cv2.line(img, (int(keypoints[a, 0]), int(keypoints[a, 1])),
                             (int(keypoints[b, 0]), int(keypoints[b, 1])), colour, 1, cv2.LINE_AA)
    return img

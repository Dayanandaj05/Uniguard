"""Annotated MP4: boxes, IDs, skeletons, level banner, score timeline and a templated reason."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
         (12, 14), (14, 16), (0, 5), (0, 6)]
MIN_WIDTH = 640  # smaller frames are enlarged so text and boxes stay legible
COLOURS = {"Normal": (0, 160, 0), "Watch": (160, 110, 70), "Potential": (0, 165, 255), "Critical": (0, 0, 220)}


RANK = {"Normal": 0, "Potential": 1, "Critical": 2}


def window_at(windows: list[dict[str, Any]], frame: int) -> dict[str, Any]:
    """The latest window that has started by this frame."""
    return [w for w in windows if w["start_frame"] <= frame][-1]


def view_at(windows: list[dict[str, Any]], frame: int) -> dict[str, Any]:
    """What to show at this frame: a distress event appears from the frame it starts, not from its window's start.

    A window covering this frame whose event has already started still counts after the next window has begun.
    """
    w = window_at(windows, frame)
    if w.get("event_frame") is not None and frame < w["event_frame"]:
        w = {**w, **w["before"]}
    for other in windows:
        at = other.get("event_frame")
        if at is not None and at <= frame < other["end_frame"] and RANK[other["level"]] > RANK[w["level"]]:
            w = other
    return w


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float, colour=(255, 255, 255)) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def draw_frame(frame: np.ndarray, i: int, tracked: Mapping[str, Any], result: Mapping[str, Any],
               conf_min: float = 0.3) -> np.ndarray:
    """Frame with overlays, plus a banner above and a timeline below."""
    scale = max(1.0, MIN_WIDTH / frame.shape[1])
    img = frame.copy() if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    w = view_at(result["windows"], i)
    flagged = set(str(w["track_id"]).split(",")) if w["level"] != "Normal" else set()
    for tid, kpts, boxes in zip(tracked["track_ids"], tracked["tracks"], tracked["boxes"]):
        if boxes[i] is None:
            continue
        colour = COLOURS[w["level"]] if tid in flagged else (200, 200, 200)
        x1, y1, x2, y2 = (int(v * scale) for v in boxes[i])
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        _text(img, f"ID {tid}" + (" (heuristic attribution)" if tid in flagged else ""),
              (x1, max(12, y1 - 4)), 0.45, colour)
        k = np.asarray(kpts[i]).astype(float).copy()
        k[:, :2] *= scale
        for a, b in EDGES:
            if k[a, 2] >= conf_min and k[b, 2] >= conf_min:
                cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), colour, 1, cv2.LINE_AA)
    width = img.shape[1]
    banner = np.full((48, width, 3), COLOURS[w["level"]], np.uint8)
    _text(banner, f"{w['level']}" + (f": {w['category']}" if w["category"] else "")
          + f"   t={i / result['fps']:.1f}s", (8, 20), 0.6)
    _text(banner, f"Why: {w['why']}" if w["level"] != "Normal" else "", (8, 40), 0.45)
    line = np.full((40, width, 3), 30, np.uint8)
    n = result["num_frames"]
    for win in result["windows"]:
        x1, x2 = int(win["start_frame"] / n * width), int(win["end_frame"] / n * width)
        y = 38 - int(34 * win["p_abnormal"])
        level = win["level"]
        if win.get("event_frame") is not None:  # the part before the event keeps the earlier colour
            x0, x1 = x1, max(x1, int(win["event_frame"] / n * width))
            cv2.line(line, (x0, y), (x1, y), COLOURS[win["before"]["level"]], 2)
        cv2.line(line, (x1, y), (max(x1 + 1, x2), y), COLOURS[level], 2)
    cursor = int(i / n * width)
    cv2.line(line, (cursor, 0), (cursor, 39), (255, 255, 255), 1)
    _text(line, "score", (4, 12), 0.35, (180, 180, 180))
    return np.vstack([banner, img, line])


def render(video: str | Path, tracked: Mapping[str, Any], result: Mapping[str, Any], out: str | Path) -> Path:
    """Write the annotated video."""
    cap, writer, i = cv2.VideoCapture(str(video)), None, 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= result["num_frames"]:
            break
        img = draw_frame(frame, i, tracked, result)
        if writer is None:
            for codec in ("avc1", "mp4v"):  # avc1 plays in browsers; not every OpenCV build has it
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), result["fps"],
                                         (img.shape[1], img.shape[0]))
                if writer.isOpened():
                    break
            else:
                raise RuntimeError("this OpenCV build cannot write MP4 video (no avc1 or mp4v codec)")
        writer.write(img)
        i += 1
    cap.release()
    if writer is None:
        raise ValueError(f"no frames decoded: {Path(video).name}")
    writer.release()
    return Path(out)

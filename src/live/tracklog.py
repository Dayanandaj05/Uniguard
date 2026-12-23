"""Tracker output per frame, and the same dictionary `track_video` returns, cut out for one window."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class Tracked:
    """One processed frame: who is where. `people` maps track id to (box [x1, y1, x2, y2], keypoints [17, 3])."""

    ts: float
    shape: tuple[int, int]  # height, width; the pixels stay in the frame buffer, not here
    people: dict[str, tuple[list[float], np.ndarray]]
    confirmed: set[str]


def step_tracker(tracker: Any, frame: np.ndarray, detections: Sequence[tuple]) -> "tuple[dict, set[str]]":
    """One DeepSORT update, read out the same way `src/frontend/tracks.track_video` does it."""
    raw = [(box, score, "person") for box, score, _ in detections]
    tracks = tracker.update_tracks(raw, frame=frame, others=[k for _, _, k in detections])
    people, confirmed = {}, set()
    for t in tracks:
        if t.time_since_update != 0:
            continue  # predicted only: not detected in this frame
        kpts = t.get_det_supplementary()
        if kpts is None:
            continue
        box = [float(v) for v in t.to_ltrb(orig=True)]
        people[str(t.track_id)] = (box, np.asarray(kpts, dtype=np.float32))
        if t.is_confirmed():
            confirmed.add(str(t.track_id))
    return people, confirmed


def on_every_frame(tracked: dict[str, Any], records: Sequence[Tracked], times: Sequence[float], seconds: float,
                   max_gap_s: float = 0.25) -> dict[str, Any]:
    """Boxes of `window_tracks` laid out on every captured frame, borrowing from the nearest processed one.

    The per-person module picks its frames by position (every 0.2 s), so it needs the camera's own
    frame grid to pick the same frames as file analysis when tracking has skipped some.
    """
    if not records:
        return {**tracked, "fps": len(times) / seconds, "num_frames": len(times), "boxes": [], "track_ids": []}
    stamps = np.asarray([r.ts for r in records])
    at = np.asarray(times, dtype=float)
    after = np.clip(np.searchsorted(stamps, at), 0, len(stamps) - 1)
    before = np.clip(after - 1, 0, len(stamps) - 1)
    near = np.where(np.abs(stamps[before] - at) < np.abs(stamps[after] - at), before, after)
    usable = np.abs(stamps[near] - at) <= max_gap_s
    boxes = [[b[j] if ok else None for j, ok in zip(near, usable)] for b in tracked["boxes"]]
    return {"fps": len(times) / seconds, "num_frames": len(times), "track_ids": tracked["track_ids"], "boxes": boxes}


def window_tracks(records: Sequence[Tracked], seconds: float) -> dict[str, Any]:
    """`track_video`-shaped result for the processed frames of a window that spans `seconds`.

    fps is the rate frames were actually processed at, so pose rules measure speeds in real time even
    when frames were dropped.
    """
    n = len(records)
    confirmed = set().union(*(r.confirmed for r in records)) if records else set()
    ids = [t for t in dict.fromkeys(t for r in records for t in r.people) if t in confirmed]
    tracks, boxes = [], []
    for tid in ids:
        keypoints = np.zeros((n, 17, 3), dtype=np.float32)
        box: list[list[float] | None] = [None] * n
        for i, r in enumerate(records):
            if tid in r.people:
                box[i], keypoints[i] = r.people[tid]
        tracks.append(keypoints)
        boxes.append(box)
    height, width = records[0].shape if records else (0, 0)
    return {"fps": n / seconds if seconds > 0 else 0.0, "num_frames": n, "width": width, "height": height,
            "track_ids": ids, "tracks": tracks, "boxes": boxes}

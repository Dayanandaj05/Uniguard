"""Heuristic track attribution for UniGuard alerts (CONTEXT.md section 12).

All attribution results are explicitly tagged `"heuristic attribution"` because
automated track ranking/proximity cannot definitively distinguish perpetrator,
victim, or bystander in general surveillance scenes (CONTEXT.md section 19).
"""

from __future__ import annotations

import itertools
from typing import Any, Mapping

import numpy as np

from src.person.pose_rules import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
)

ATTRIBUTION_LABEL = "heuristic attribution"


def _track_keypoint_speed(
    keypoints: np.ndarray,
    fps: float,
    conf_min: float = 0.3,
) -> float:
    """Compute peak normalized keypoint speed across valid consecutive frames."""
    pts = np.asarray(keypoints, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[1:] != (17, 3) or pts.shape[0] < 2:
        return 0.0

    valid = (
        np.isfinite(pts[..., 0])
        & np.isfinite(pts[..., 1])
        & np.isfinite(pts[..., 2])
        & (pts[..., 2] >= conf_min)
    )

    # Estimate median torso length for resolution-invariant speed when available.
    torso_vals: list[float] = []
    for t in range(pts.shape[0]):
        sh = [i for i in (LEFT_SHOULDER, RIGHT_SHOULDER) if valid[t, i]]
        hp = [i for i in (LEFT_HIP, RIGHT_HIP) if valid[t, i]]
        if sh and hp:
            sh_mid = np.mean(pts[t, sh, :2], axis=0)
            hp_mid = np.mean(pts[t, hp, :2], axis=0)
            tl = float(np.linalg.norm(sh_mid - hp_mid))
            if tl >= 10.0:
                torso_vals.append(tl)
    scale = float(np.median(torso_vals)) if torso_vals else 1.0

    peak_speed = 0.0
    for t in range(1, pts.shape[0]):
        both_valid = valid[t - 1] & valid[t]
        if not np.any(both_valid):
            continue
        diffs = pts[t, both_valid, :2] - pts[t - 1, both_valid, :2]
        speeds = (np.linalg.norm(diffs, axis=1) * fps) / scale
        frame_peak = float(np.max(speeds))
        if frame_peak > peak_speed:
            peak_speed = frame_peak
    return peak_speed


def attribute_pose_event(
    track_keypoints: Mapping[int | str, np.ndarray],
    fps: float,
    conf_min: float = 0.3,
) -> dict[str, Any]:
    """Attribute a pose/distress event to the track with highest keypoint speed."""
    if not track_keypoints:
        return {
            "attribution_label": ATTRIBUTION_LABEL,
            "event_type": "pose",
            "track_id": None,
            "track_ids": [],
            "reason": "heuristic attribution: no tracked skeletons in window",
        }

    speeds: dict[str, float] = {
        str(tid): _track_keypoint_speed(kpts, fps=fps, conf_min=conf_min)
        for tid, kpts in track_keypoints.items()
    }
    best_tid = max(speeds, key=lambda k: speeds[k])
    return {
        "attribution_label": ATTRIBUTION_LABEL,
        "event_type": "pose",
        "track_id": best_tid,
        "track_ids": [best_tid],
        "peak_keypoint_speed": speeds[best_tid],
        "all_track_speeds": speeds,
        "reason": f"heuristic attribution: highest keypoint speed by track {best_tid}",
    }


def attribute_violence_event(
    track_boxes: Mapping[int | str, np.ndarray],
) -> dict[str, Any]:
    """Attribute a violence event to the closest interacting pair of tracks.

    `track_boxes` maps each track_id to `[T, 4]` `(x1, y1, x2, y2)` boxes, where
    frames without detections may be `NaN`.
    """
    if len(track_boxes) == 0:
        return {
            "attribution_label": ATTRIBUTION_LABEL,
            "event_type": "violence",
            "track_id": None,
            "track_ids": [],
            "reason": "heuristic attribution: no tracked persons in window",
        }

    if len(track_boxes) == 1:
        only_tid = str(next(iter(track_boxes)))
        return {
            "attribution_label": ATTRIBUTION_LABEL,
            "event_type": "violence",
            "track_id": only_tid,
            "track_ids": [only_tid],
            "min_distance_norm": None,
            "reason": f"heuristic attribution: single track {only_tid} present",
        }

    ids = [str(k) for k in track_boxes.keys()]
    arrays = {str(k): np.asarray(v, dtype=np.float64) for k, v in track_boxes.items()}

    best_pair: tuple[str, str] | None = None
    best_dist = float("inf")

    for tid_a, tid_b in itertools.combinations(ids, 2):
        ba = arrays[tid_a]
        bb = arrays[tid_b]
        n_frames = min(ba.shape[0], bb.shape[0])
        for t in range(n_frames):
            box_a = ba[t]
            box_b = bb[t]
            if not (np.all(np.isfinite(box_a)) and np.all(np.isfinite(box_b))):
                continue
            ca = np.array([(box_a[0] + box_a[2]) * 0.5, (box_a[1] + box_a[3]) * 0.5])
            cb = np.array([(box_b[0] + box_b[2]) * 0.5, (box_b[1] + box_b[3]) * 0.5])
            ha = max(1.0, float(box_a[3] - box_a[1]))
            hb = max(1.0, float(box_b[3] - box_b[1]))
            mean_h = 0.5 * (ha + hb)
            norm_dist = float(np.linalg.norm(ca - cb)) / mean_h
            if norm_dist < best_dist:
                best_dist = norm_dist
                best_pair = (tid_a, tid_b)

    if best_pair is None:
        first_tid = ids[0]
        return {
            "attribution_label": ATTRIBUTION_LABEL,
            "event_type": "violence",
            "track_id": first_tid,
            "track_ids": [first_tid],
            "min_distance_norm": None,
            "reason": f"heuristic attribution: tracks did not co-occur; defaulted to {first_tid}",
        }

    return {
        "attribution_label": ATTRIBUTION_LABEL,
        "event_type": "violence",
        "track_id": f"{best_pair[0]},{best_pair[1]}",
        "track_ids": [best_pair[0], best_pair[1]],
        "min_distance_norm": float(best_dist),
        "reason": (
            f"heuristic attribution: closest interacting pair tracks "
            f"{best_pair[0]} and {best_pair[1]} (norm_dist={best_dist:.3f})"
        ),
    }


def attribute_alert(
    *,
    category: str,
    track_keypoints: Mapping[int | str, np.ndarray] | None = None,
    track_boxes: Mapping[int | str, np.ndarray] | None = None,
    fps: float = 30.0,
    conf_min: float = 0.3,
) -> dict[str, Any]:
    """Dispatch heuristic attribution by alert category."""
    if category.lower() == "violence" and track_boxes is not None:
        return attribute_violence_event(track_boxes)
    if track_keypoints is not None:
        return attribute_pose_event(track_keypoints, fps=fps, conf_min=conf_min)
    if track_boxes is not None:
        return attribute_violence_event(track_boxes)
    return {
        "attribution_label": ATTRIBUTION_LABEL,
        "event_type": category,
        "track_id": None,
        "track_ids": [],
        "reason": "heuristic attribution: no track observations available",
    }


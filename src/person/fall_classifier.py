"""Learned fall classifier on per-track keypoint sequences (COCO-17).

Distances are in torso lengths, so features do not depend on image size. Features describe what a
single threshold rule cannot: how fast the hips drop, the final posture and whether the person stays down.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.person.pose_rules import evaluate_track_pose

FEATURES = ("max_drop_speed", "max_torso_angle", "end_torso_angle", "end_hip_height", "frac_lying",
            "end_aspect", "aspect_change", "end_motion", "rule_score")
MIN_FRAMES = 10


def track_features(track: np.ndarray, fps: float, cfg: Mapping[str, Any]) -> np.ndarray | None:
    """Feature vector for one track (T, 17, 3), or None if too few frames show shoulders and hips."""
    t = np.asarray(track, dtype=np.float64)
    vis = t[..., 2] >= cfg["conf_min"]

    def mid(a: int, b: int) -> np.ndarray:
        pts = np.where(vis[:, [a, b], None], t[:, [a, b], :2], 0.0).sum(1)
        n = vis[:, [a, b]].sum(1)
        return np.where(n[:, None] > 0, pts / np.maximum(n, 1)[:, None], np.nan)

    sh, hip, ankle = mid(5, 6), mid(11, 12), mid(15, 16)
    vec = sh - hip
    ok = np.isfinite(vec).all(1)
    if ok.sum() < MIN_FRAMES:
        return None
    frames = np.where(ok)[0]
    torso = float(np.percentile(np.linalg.norm(vec[ok], axis=1), 75)) or 1.0
    angle = np.degrees(np.arctan2(np.abs(vec[ok, 0]), -vec[ok, 1]))  # 0 upright, 180 head down
    y = hip[ok, 1] / torso
    step = max(1, int(round(fps * 0.5)))
    drop = 0.0
    for i, f in enumerate(frames):
        j = np.searchsorted(frames, f + step)
        if j < len(frames):
            drop = max(drop, (y[j] - y[i]) / ((frames[j] - f) / fps))
    end = frames >= frames[-1] - int(fps)
    height = (ankle[ok, 1] - hip[ok, 1]) / torso
    seen = np.isfinite(height)
    end_height = float(np.median(height[end & seen])) if (end & seen).any() else 1.0
    aspect = np.full(len(frames), np.nan)
    for i, f in enumerate(frames):
        p = t[f, vis[f], :2]
        span = p.max(0) - p.min(0)
        aspect[i] = np.log((span[0] + 1.0) / (span[1] + 1.0))
    xy = hip[ok][end] / torso
    motion = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).mean() * fps) if len(xy) > 1 else 0.0
    rule = evaluate_track_pose(t, fps=fps, config=cfg).fall
    return np.array([drop, angle.max(), np.median(angle[end]), end_height, (angle > 60).mean(),
                     np.median(aspect[end]), np.median(aspect[end]) - np.percentile(aspect, 10), motion,
                     rule.score if rule.state == "yes" else 0.0])


def load_fall_model(path: str | Path = "cache/fall/fall_classifier.joblib") -> dict[str, Any] | None:
    """Saved {model, threshold}, or None so callers keep the threshold rule."""
    import joblib

    return joblib.load(path) if Path(path).is_file() else None


def clip_features(clip: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[np.ndarray]:
    """Features of every usable track, longest (most visible) track first."""
    tracks = sorted((np.asarray(t, dtype=np.float64) for t in clip["tracks"]),
                    key=lambda t: -(t[..., 2] >= cfg["conf_min"]).sum())
    return [f for t in tracks if (f := track_features(t, clip["fps"], cfg)) is not None]


def clip_score(model: Any, clip: Mapping[str, Any], cfg: Mapping[str, Any]) -> float:
    """Highest fall probability over tracks; 0 if no track is usable."""
    feats = clip_features(clip, cfg)
    return float(model.predict_proba(np.stack(feats))[:, 1].max()) if feats else 0.0


def video_fall_score(tracked: Mapping[str, Any], bounds: list[tuple[int, int]], cfg: Mapping[str, Any],
                     saved: Mapping[str, Any]) -> float:
    """Highest fall probability of any track in any window, 0 unless it reaches the saved threshold."""
    feats = [f for t in tracked["tracks"] for s, e in bounds
             if (f := track_features(np.asarray(t)[s:e], tracked["fps"], cfg)) is not None]
    if not feats:
        return 0.0
    best = float(saved["model"].predict_proba(np.stack(feats))[:, 1].max())
    return best if best >= saved["threshold"] else 0.0

"""Distress module (paper 2, posture only): postures held for at least a second.

Postures: lying down (shoulder-hip line > 45 degrees from vertical), crouching, hands covering the
face, raising hands. Emotion is left out for now. As in the paper's rule table, a distress posture
with no emotion reading is "Potential Distress". Missing keypoints give "unknown", never "no".
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.person.pose_rules import evaluate_track_pose

# posture -> COCO joints that decide it (highlighted in the evidence clip)
JOINTS = {"lying down": (5, 6, 11, 12), "crouching": (11, 12, 13, 14, 15, 16),
          "hands covering face": (0, 9, 10), "raising hands": (5, 6, 9, 10), "fall": (5, 6, 11, 12)}
# seconds a posture must be held before it alerts; None switches the cue off. Chosen on the tuning clips
# so that posture alerts fire on at most 5% of normal ones (crouching never fitted within that).
HOLD_SECONDS: dict[str, float | None] = {"lying down": 3.0, "crouching": None,
                                         "hands covering face": 2.0, "raising hands": 1.0}


def _held(states: list[str], frames: int) -> bool:
    run = 0
    for s in states:
        run = run + 1 if s == "yes" else 0
        if run >= frames:
            return True
    return False


def _lying(k: np.ndarray, conf: float) -> list[str]:
    out = []
    for f in k:
        sh = f[[5, 6]][f[[5, 6], 2] >= conf]
        hp = f[[11, 12]][f[[11, 12], 2] >= conf]
        if not len(sh) or not len(hp):
            out.append("unknown")
            continue
        v = sh[:, :2].mean(0) - hp[:, :2].mean(0)
        out.append("yes" if np.degrees(np.arctan2(abs(v[0]), -v[1])) > 45 else "no")
    return out


def _raising(k: np.ndarray, conf: float) -> list[str]:
    """Both wrists higher than the nose."""
    seen = (k[:, [0, 9, 10], 2] >= conf).all(1)
    up = (k[:, 9, 1] < k[:, 0, 1]) & (k[:, 10, 1] < k[:, 0, 1])
    return ["unknown" if not s else "yes" if u else "no" for s, u in zip(seen, up)]


def distress_cues(keypoints: np.ndarray, fps: float, cfg: Mapping[str, Any],
                  holds: Mapping[str, float | None] = HOLD_SECONDS) -> list[str]:
    """Names of the distress postures one track holds somewhere in this window."""
    k = np.asarray(keypoints, dtype=np.float64)
    res = evaluate_track_pose(k, fps=fps, config=cfg)
    states = {"lying down": _lying(k, cfg["conf_min"]), "crouching": res.crouch.frame_states,
              "hands covering face": res.hands_over_face.frame_states,
              "raising hands": _raising(k, cfg["conf_min"])}
    return [name for name, s in states.items()
            if holds.get(name) is not None and _held(s, max(1, int(round(holds[name] * fps))))]

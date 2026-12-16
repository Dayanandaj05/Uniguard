"""Grid-search one pose rule's thresholds (fall, crouch or aggressive_motion) on TUNING keypoints only.

The reported scores are in-sample (tuning), not an evaluation. Refuses any directory named "test".
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.person.pose_rules import evaluate_track_pose, load_pose_rules_config

GRIDS = {
    "fall": {"fall_angle_deg": [35.0, 45.0, 55.0, 65.0],
             "fall_drop_rate": [0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0],
             "fall_window_seconds": [0.5, 1.0, 1.5]},
    "crouch": {"crouch_angle_deg": [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
               "crouch_height_ratio": [0.0, 0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3]},
    "aggressive_motion": {"aggressive_speed_threshold": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0],
                          "aggressive_smooth_frames": [1, 3, 5, 9]},
}
# Which clips count for a rule, as (positive actions, negative actions); fall uses the clip labels.
ACTIONS = {"crouch": ({"squat"}, {"walk_in_place", "walking", "sit_stand"}),
           "aggressive_motion": ({"boxing"}, {"walking", "walk_in_place", "sit_stand"})}


def load_clips(folder: Path) -> list[dict[str, Any]]:
    """Tracks JSONs as dicts with numpy keypoints."""
    if "test" in folder.resolve().name.lower():
        raise SystemExit("Refusing to tune on a test directory.")
    clips = []
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text())
        d["tracks"] = [np.asarray(t, dtype=np.float64) for t in d["tracks"]]
        clips.append(d)
    if not clips:
        raise SystemExit(f"No keypoint JSON files in {folder}")
    return clips


def for_rule(clips: list[dict[str, Any]], rule: str) -> list[dict[str, Any]]:
    """The clips relevant to a rule, labelled for it."""
    if rule == "fall":
        return clips
    pos, neg = ACTIONS[rule]
    return [{**c, "label": int(c["action"] in pos)} for c in clips if c["action"] in pos | neg]


def score(clips: list[dict[str, Any]], cfg: Mapping[str, Any], rule: str = "fall") -> dict[str, Any]:
    """Clip-level metrics of one rule alone: positive if any track fires."""
    y = [int(c["label"]) for c in clips]
    p = [int(any(evaluate_track_pose(t, fps=c["fps"], config=cfg).__dict__[rule].state == "yes"
                 for t in c["tracks"]))
         for c in clips]
    return {"precision": float(precision_score(y, p, zero_division=0)),
            "recall": float(recall_score(y, p, zero_division=0)),
            "f1": float(f1_score(y, p, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def tune(clips: list[dict[str, Any]], base: Mapping[str, Any],
         rule: str = "fall") -> tuple[dict[str, float], dict[str, Any]]:
    """Best grid point by F1; ties go to the values closest to the starting point."""
    best: tuple[float, float, dict[str, float], dict[str, Any]] | None = None
    grid = GRIDS[rule]
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        m = score(clips, {**base, **params}, rule)
        distance = sum(abs(params[k] - base[k]) / max(base[k], 1.0) for k in grid)
        if best is None or (m["f1"], -distance) > (best[0], -best[1]):
            best = (m["f1"], distance, params, m)
    assert best is not None
    return best[2], best[3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input_dir", default="cache/distress_keypoints/tuning")
    ap.add_argument("--rule", choices=list(GRIDS), default="fall")
    ap.add_argument("--data_source", default="public_fall_clips_tuning (UR Fall, GMDCSA24 subjects 2 and 3)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sources", nargs="+", help="tune on these sources only; others are reported separately")
    a = ap.parse_args()
    out = Path(a.out or f"outputs/results/pose_tuning_{a.rule}.json")
    clips = for_rule(load_clips(Path(a.input_dir)), a.rule)
    base = load_pose_rules_config()
    fit = [c for c in clips if not a.sources or c.get("source") in a.sources]
    params, tuned = tune(fit, base, a.rule)
    result = {
        "data_source": a.data_source, "rule": a.rule,
        "split": "tuning", "note": "In-sample: thresholds were chosen on these clips.",
        "tuned_on_sources": a.sources or "all", "num_clips": len(fit), "positives": sum(int(c["label"]) for c in fit),
        "clips_without_tracks": sum(not c["tracks"] for c in clips),
        "starting_point": {**{k: base[k] for k in GRIDS[a.rule]}, "metrics": score(fit, base, a.rule)},
        "tuned": {**params, "metrics": tuned},
        "by_source": {s: score([c for c in clips if c["source"] == s], {**base, **params}, a.rule)
                      for s in sorted({c["source"] for c in clips})},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Grid-search the fall rule thresholds on the distress TUNING keypoints only.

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

GRID = {
    "fall_angle_deg": [35.0, 45.0, 55.0, 65.0],
    "fall_drop_rate": [0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0],
    "fall_window_seconds": [0.5, 1.0, 1.5],
}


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


def score(clips: list[dict[str, Any]], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Clip-level metrics of the fall rule alone: positive if any track fires."""
    y = [int(c["label"]) for c in clips]
    p = [int(any(evaluate_track_pose(t, fps=c["fps"], config=cfg).fall.state == "yes" for t in c["tracks"]))
         for c in clips]
    return {"precision": float(precision_score(y, p, zero_division=0)),
            "recall": float(recall_score(y, p, zero_division=0)),
            "f1": float(f1_score(y, p, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def tune(clips: list[dict[str, Any]], base: Mapping[str, Any]) -> tuple[dict[str, float], dict[str, Any]]:
    """Best grid point by F1; ties go to the values closest to the starting point."""
    best: tuple[float, float, dict[str, float], dict[str, Any]] | None = None
    for values in itertools.product(*GRID.values()):
        params = dict(zip(GRID, values))
        m = score(clips, {**base, **params})
        distance = sum(abs(params[k] - base[k]) / base[k] for k in GRID)
        if best is None or (m["f1"], -distance) > (best[0], -best[1]):
            best = (m["f1"], distance, params, m)
    assert best is not None
    return best[2], best[3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input_dir", default="cache/distress_keypoints/tuning")
    ap.add_argument("--out", default="outputs/results/pose_tuning_fall.json")
    a = ap.parse_args()
    clips = load_clips(Path(a.input_dir))
    base = load_pose_rules_config()
    params, tuned = tune(clips, base)
    result = {
        "data_source": "public_fall_clips_tuning (UR Fall, GMDCSA24 subjects 2 and 3)",
        "split": "tuning", "note": "In-sample: thresholds were chosen on these clips.",
        "num_clips": len(clips), "falls": sum(int(c["label"]) for c in clips),
        "clips_without_tracks": sum(not c["tracks"] for c in clips),
        "starting_point": {**{k: base[k] for k in GRID}, "metrics": score(clips, base)},
        "tuned": {**params, "metrics": tuned},
        "by_source": {s: score([c for c in clips if c["source"] == s], {**base, **params})
                      for s in sorted({c["source"] for c in clips})},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

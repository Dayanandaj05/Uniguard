"""Operating-point comparison: what each false-alarm budget costs and buys. Changes no live setting.

Same procedure as tune_alarms.py (thresholds from normal tuning clips; fall from leave-one-subject-out
scores), repeated for several budgets. Recall is measured on the fall tuning clips, RWF validation and
UCF validation. Writes outputs/results/alarm_budget_sweep.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_alarms import fall_scores, person_validation, persistent
from src.person.pose_rules import load_pose_rules_config

BUDGETS = (0.05, 0.10, 0.15, 0.20)


def threshold_for(normal: np.ndarray, budget: float) -> float:
    """Lowest threshold that at most `budget` of the normal scores reach."""
    ordered = np.sort(np.asarray(normal, dtype=float))[::-1]
    allowed = int(budget * len(ordered))
    return float(np.nextafter(ordered[allowed], np.inf)) if allowed < len(ordered) else float(ordered[-1])


def main() -> None:
    cfg = load_pose_rules_config()
    clips = [json.loads(f.read_text()) for f in sorted(Path("cache/alarms/tuning").glob("*.json"))]
    normal = np.array([c["label"] == 0 for c in clips])
    oof, y = fall_scores(cfg)
    cata = np.array([persistent(c["cata"]) for c in clips])
    person = np.array([max((p for w in c["people"] for _, p in w.values()), default=0.0) for c in clips])
    val = np.load("cache/kaggle_runs/cata-thresholds/out/cata_val_scores.npz")
    out: dict = {"data_source": "distress tuning clips (UR Fall, GMDCSA24); RWF val; UCF val", "rows": []}
    for b in BUDGETS:
        tf, tv, ts = threshold_for(oof[y == 0], b), threshold_for(cata[normal], b), threshold_for(person[normal], b)
        s, l = val["scores"], val["labels"]
        out["rows"].append({
            "budget": b,
            "fall": {"threshold": tf, "recall": float((oof[y == 1] >= tf).mean()), "false_alarm_rate": float((oof[y == 0] >= tf).mean())},
            "violence": {"threshold": tv, "recall": float((s[l == 1] >= tv).mean()), "false_alarm_rate": float((s[l == 0] >= tv).mean()),
                         "normal_clip_rate": float((cata[normal] >= tv).mean())},
            "suspicious": {"threshold": ts, "normal_clip_rate": float((person[normal] >= ts).mean()),
                           **person_validation("cache/person/ucf_person.npz", "weights/person_crime.pt", ts)}})
    Path("outputs/results/alarm_budget_sweep.json").write_text(json.dumps(out, indent=2))
    print(f"{'budget':>6} | {'fall thr/rec/FA':>22} | {'violence thr/rec/FA(val)':>26} | {'suspicious thr/rec/FA':>24}")
    for r in out["rows"]:
        f, v, s = r["fall"], r["violence"], r["suspicious"]
        print(f"{r['budget']:>6.0%} | {f['threshold']:.3f} {f['recall']:.2f} {f['false_alarm_rate']:.2f}"
              f" | {v['threshold']:.4f} {v['recall']:.2f} {v['false_alarm_rate']:.2f}"
              f" | {s['threshold']:.4f} {s['recall']:.2f} {s['false_alarm_rate']:.2f}")


if __name__ == "__main__":
    main()

"""Replay cached tracks and scores through the real alert code at each budget's thresholds.

Reads thresholds from outputs/results/alarm_budget_sweep.json. Changes no live setting.
Writes outputs/results/alarm_replay_budget.json.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_alarms import Cached
from run_pipeline import alert_config
from src.app.pipeline import analyse

MODULES = ("Distress", "Violence", "Suspicious activity")


def main() -> None:
    sweep = json.loads(Path("outputs/results/alarm_budget_sweep.json").read_text())["rows"]
    base_fall = joblib.load("cache/fall/fall_classifier.joblib")
    report: dict = {"data_source": "cached scores: distress tuning clips (tuned on); MEVA normal footage (not tuned on, not hand-checked)",
                    "posture_holds": "live values (unchanged)", "budgets": {}}
    for row in sweep:
        fall = dict(base_fall, threshold=row["fall"]["threshold"])
        t1 = row["violence"]["threshold"]
        cfg = replace(alert_config(), t1_potential=t1, release_threshold=t1 * 2 / 3)
        res: dict = {}
        for which in ("tuning", "meva"):
            rows = []
            for f in sorted(Path("cache/alarms", which).glob("*.json")):
                c = json.loads(f.read_text())
                r = analyse(c, violence=lambda i, c=c: (c["cata"][i], None), alert_cfg=cfg, fall_model=fall,
                            suspicious=Cached(c["people"], row["suspicious"]["threshold"], c["fps"], c["num_frames"]))
                rows.append((c["label"], [a["module"] for a in r["alerts"]], c["num_frames"] / c["fps"]))
            for label, kind in ((0, "normal"), (1, "fall")):
                g = [x for x in rows if x[0] == label]
                if not g:
                    continue
                hours = sum(x[2] for x in g) / 3600
                res[f"{which}_{kind}"] = {"clips": len(g), "hours": hours,
                                          "clips_with_alert": float(np.mean([bool(x[1]) for x in g])),
                                          "alerts": sum(len(x[1]) for x in g),
                                          "alerts_per_hour": sum(len(x[1]) for x in g) / hours,
                                          "by_module": {m: sum(x[1].count(m) for x in g) for m in MODULES}}
        report["budgets"][f"{row['budget']:.2f}"] = res
    Path("outputs/results/alarm_replay_budget.json").write_text(json.dumps(report, indent=2))
    for b, res in report["budgets"].items():
        print(f"budget {b}")
        for k, v in res.items():
            print(f"  {k:14} clips {v['clips']:>3}  with alert {v['clips_with_alert']:.0%}  alerts {v['alerts']:>3}  per hour {v['alerts_per_hour']:.1f}  {v['by_module']}")


if __name__ == "__main__":
    main()

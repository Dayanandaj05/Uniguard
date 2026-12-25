"""The Performance screen's figures for the model set in use (`demo-mission`). Writes configs/demo_results_mission.json.

    python scripts/mission_results.py

Violence: the retrained model's out-of-fold scores at the live Potential threshold (cross-validation, not a test set).
The fall and suspicious-activity models are unchanged, so their rows are copied from configs/demo_results_new.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    threshold = yaml.safe_load((ROOT / "configs/demo_mission.yaml").read_text())["thresholds"]["violence_potential"]
    with (ROOT / "weights/mission/violence/oof.csv").open(newline="") as fh:
        rows = [(int(float(r["label"])), float(r["p"]) >= threshold) for r in csv.DictReader(fh)]
    tp = sum(y and f for y, f in rows)
    fp = sum(f and not y for y, f in rows)
    positives = sum(y for y, _ in rows)
    negatives = len(rows) - positives
    recall, false_rate = tp / positives, fp / negatives
    violence = {"category": "Violence", "model": "VideoMAE-Base, retrained 25 Dec", "dataset": "RWF-2000 training folder",
                "n": len(rows), "protocol": "grouped 5-fold cross-validation, not a test set",
                "accuracy": (tp + negatives - fp) / len(rows), "balanced_accuracy": (recall + 1 - false_rate) / 2,
                "recall": recall, "precision": tp / (tp + fp), "f1": 2 * tp / (tp + fp + positives),
                "false_alarm_rate": false_rate, "majority_baseline": max(positives, negatives) / len(rows)}
    old = json.loads((ROOT / "configs/demo_results_new.json").read_text())
    kept = [r for r in old["rows"] if r["category"] != "Violence"]
    earlier = [dict(r, model=r["model"].replace(" (in this demo)", " (previous)"))
               for r in old["rows"] if r["category"] == "Violence"]
    out = dict(old, data_source="weights/mission/violence/oof.csv (violence); configs/demo_results_new.json (rest)",
               rows=[violence, *kept, *earlier])
    (ROOT / "configs/demo_results_mission.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(violence, indent=1))


if __name__ == "__main__":
    main()

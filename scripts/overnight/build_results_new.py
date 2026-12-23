"""Numbers on the Results screen of the demo-new config, read from result files (configs/demo_results_new.json).

    python scripts/overnight/build_results_new.py      # no model is run; scores saved tonight are only re-thresholded
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from violence_metrics import RUNS, metrics, rows as read_csv  # noqa: E402


def load(p: str) -> dict:
    return json.loads(Path(p).read_text())


def main() -> None:
    old = load("configs/demo_results.json")
    demo = yaml.safe_load(Path("configs/demo_new.yaml").read_text())
    violence, falls, ucf = (load(f"outputs/overnight/{n}.json") for n in ("violence", "falls", "ucf_test"))
    test = read_csv(RUNS / "vtest/out/rwf_test_scores.csv")
    y = np.array([int(r["label"]) for r in test])
    t = demo["thresholds"]["violence_potential"]
    at_demo = metrics(y, np.array([float(r["primary"]) for r in test]), t,
                      np.array([Path(r["name"]).stem.rsplit("_", 1)[0] for r in test]))
    pick = lambda m: {k: m[k] for k in ("accuracy", "balanced_accuracy", "recall", "precision", "f1",
                                        "false_alarm_rate", "majority_baseline") if k in m}
    row = lambda category, model, dataset, n, protocol, m: {"category": category, "model": model, "dataset": dataset,
                                                            "n": n, "protocol": protocol, **pick(m)}
    keep = old["rows"]
    primary = violence["rwf_test_primary"]
    ucf = ucf | {"majority_baseline": ucf["majority_baseline_accuracy"]}
    table = [
        row("Violence", "VideoMAE-Base, overnight (in this demo)", "RWF-2000", 400,
            f"official test folder, demo threshold {t:.3f}", at_demo),
        row("Violence", "same model", "RWF-2000", 400,
            f"official test folder, pre-registered threshold {primary['threshold']:.3f} (headline)", primary),
        row("Violence", "CATA CNN-LSTM (previous demo; fallback)", keep[0]["dataset"], keep[0]["n"],
            keep[0]["protocol"].replace("demo threshold", "its demo threshold"), keep[0]),
        row("Violence", "VideoMAE-Base trained on RLVS (not the demo weights)", "RLVS", 2000,
            "5-fold cross-validation, near-duplicates grouped; not paper 1's split", violence["rlvs_out_of_fold"]),
        keep[3],
        row("Falls", "new forest, yolov8m pose (NOT in the demo: false alarms on surveillance video)", "CAUCAFall", 100,
            "leave one subject out, same rooms and camera in training",
            falls["primary_leave_one_subject_out"]["acc"] | {"majority_baseline": 0.5}),
        keep[4], keep[5],
        row("Suspicious activity", "CLIP + VideoMAE scene model (NOT in the demo: whole videos only)",
            "UCF-Crime subset", ucf["n"], "test list, pre-registered threshold", ucf),
    ]
    if abs(t - primary["threshold"]) < 1e-9:  # the demo runs at the pre-registered threshold: one row is enough
        table[0]["protocol"] = f"official test folder, pre-registered threshold {t:.3f}, also the demo's"
        del table[1]
    Path("configs/demo_results_new.json").write_text(json.dumps(
        old | {"data_source": "outputs/overnight/*.json and configs/demo_results.json", "rows": table,
               "note": "Rows marked NOT in the demo are research results. CAUCAFall and the RWF and UCF test lists had "
                       "been scored before tonight."}, indent=2))
    for x in table:
        print(x["category"], x["dataset"], x["n"], f"acc {x['accuracy']:.3f}", f"recall {x['recall']:.3f}")


if __name__ == "__main__":
    main()

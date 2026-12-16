"""Metrics for the saved VideoMAE predictions. Thresholds come from validation only.

Reads the preds_{val,test}_<model>.csv files written by eval_pretrained_videomae.py and writes one JSON.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_test import boot_ci  # same source-group cluster bootstrap as our own models
from src.eval.metrics import (
    choose_threshold_max_balanced_accuracy,
    choose_threshold_max_f1,
    compute_classification_metrics,
)

MODEL_TAG = "lmazzon70_videomae-base-short-finetuned-rwf2000"


def summarise(val: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Val and test metrics at the two validation thresholds, test CIs and the gate checks."""
    thresholds = {
        "maxF1": choose_threshold_max_f1(val.label, val.score),
        "balacc": choose_threshold_max_balanced_accuracy(val.label, val.score),
    }
    out: dict[str, Any] = {"data_source": "rwf2000_real", "split": "our_val_and_official_val_as_test"}
    for name, d in (("val", val), ("test", test)):
        out[name] = {op: compute_classification_metrics(d.label, d.score, t) for op, t in thresholds.items()}
    groups = test.path.map(lambda p: re.sub(r"_\d+$", "", Path(p).stem)).to_numpy()
    out["test_ci"] = boot_ci(test.label.to_numpy(), test.score.to_numpy(), thresholds["maxF1"], groups)
    val_auc, test_auc = out["val"]["maxF1"]["auc"], out["test"]["maxF1"]["auc"]
    out["gate"] = {"val_auc_at_least_0.70": val_auc >= 0.70, "val_minus_test_auc": val_auc - test_auc,
                   "leak_flag_over_0.05": val_auc - test_auc > 0.05}
    out["note"] = ("Checkpoint training data is UNDOCUMENTED: reference baseline, not a clean comparison. "
                   "test_ci is a cluster bootstrap over source groups at the validation max-F1 threshold.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred_dir", default="outputs/results/videomae")
    ap.add_argument("--out", default="outputs/results/e2_videomae_summary.json")
    a = ap.parse_args()
    val, test = (pd.read_csv(Path(a.pred_dir) / f"preds_{s}_{MODEL_TAG}.csv") for s in ("val", "test"))
    result = summarise(val, test)
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

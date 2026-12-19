"""Violence score as an ensemble of paper-1 CATA and the fine-tuned VideoMAE: does it raise recall at equal false alarms?

Scores: cache/kaggle_runs/confirm-scores (RWF validation 256 clips, RLVS test 300 clips; one 16-frame window each; the
official RWF test is not read). Candidates: CATA, VideoMAE, and the mean of the two logits (weights 1:1, fixed, nothing
fitted). For each, the alert threshold is the one that lets 10% of the RWF validation NORMAL clips through (the live
standard budget); the RLVS test set, which neither model trained on, is then read at that threshold.

ADOPTION RULE, fixed before reading the result: the ensemble replaces CATA as the violence alert score only if on RLVS test
its recall is at least 10 points above CATA's, its false-alarm rate is at most CATA's + 2 points, and its RLVS AUC is not
below CATA's. CATA's attention and Grad-CAM stay as the explanation either way. Writes outputs/results/violence_ensemble.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for

BUDGET = 0.10
RUN = Path("cache/kaggle_runs/confirm-scores/out")


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ensemble(cata: np.ndarray, videomae: np.ndarray) -> np.ndarray:
    """Mean of the two logits, as a probability."""
    return 1 / (1 + np.exp(-(logit(cata) + logit(videomae)) / 2))


def main() -> None:
    val, test = pd.read_csv(RUN / "rwf_val.csv"), pd.read_csv(RUN / "rlvs_test.csv")
    res: dict = {"data_source": "RWF-2000 validation split (threshold) and RLVS test split (read at that threshold); official RWF test not used",
                 "budget": BUDGET, "n": {"rwf_val": len(val), "rlvs_test": len(test)}}
    for name, f in (("cata", lambda d: d.cata.values), ("videomae", lambda d: d.videomae.values),
                    ("ensemble", lambda d: ensemble(d.cata.values, d.videomae.values))):
        sv, st = f(val), f(test)
        t = threshold_for(sv[val.label.values == 0], BUDGET)
        res[name] = {"threshold": t,
                     "rwf_val": {"recall": float((sv[val.label.values == 1] >= t).mean()), "false_alarm_rate": float((sv[val.label.values == 0] >= t).mean()),
                                 "auc": float(roc_auc_score(val.label, sv))},
                     "rlvs_test": {"recall": float((st[test.label.values == 1] >= t).mean()), "false_alarm_rate": float((st[test.label.values == 0] >= t).mean()),
                                   "auc": float(roc_auc_score(test.label, st))}}
    a, b = res["cata"]["rlvs_test"], res["ensemble"]["rlvs_test"]
    res["rule"] = {"recall_up_10pts": b["recall"] >= a["recall"] + 0.10, "false_alarms_not_up_more_than_2pts": b["false_alarm_rate"] <= a["false_alarm_rate"] + 0.02,
                   "auc_not_below_cata": b["auc"] >= a["auc"]}
    res["decision"] = "adopt the ensemble" if all(res["rule"].values()) else "keep CATA alone"
    Path("outputs/results/violence_ensemble.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

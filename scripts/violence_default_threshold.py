"""A default threshold for the high-accuracy violence mode that holds up across camera domains.

Problem (violence_ensemble.json): the ensemble threshold set on RWF validation normals gave 25% false alarms on RLVS.
Fix tried here: the default is the HIGHEST of the 10%-budget thresholds of two domains' validation normal clips
(RWF validation, RLVS validation; neither is a test set). It is then read once on RLVS test, the domain-shift test.

RULE FOR SWITCHING THE MODE ON BY DEFAULT, fixed before the RLVS-validation scores existed (Kaggle job confirm-scores-val):
  on RLVS test at the default threshold the ensemble has false alarms <= 12% AND recall at least 10 points above CATA's at
  CATA's live standard threshold (0.691). Otherwise the mode stays optional (needs per-camera calibration).
Also reported: the same read on RWF validation. Writes outputs/results/violence_default_threshold.json and, if the rule
holds, the thresholds to be used (the config switch itself is a separate commit).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for
from src.experts.violence_ensemble import ensemble

BUDGET, CATA_LIVE = 0.10, 0.6910329461097718
OLD = Path("cache/kaggle_runs/confirm-scores/out")
NEW = Path("cache/kaggle_runs/confirm-scores-val/out")


def rates(s: np.ndarray, y: np.ndarray, t: float) -> dict[str, float]:
    return {"recall": float((s[y == 1] >= t).mean()), "false_alarm_rate": float((s[y == 0] >= t).mean())}


def main() -> None:
    rwf, rv, rt = (pd.read_csv(OLD / "rwf_val.csv"), pd.read_csv(NEW / "rlvs_val.csv"), pd.read_csv(OLD / "rlvs_test.csv"))
    ens = lambda d: ensemble(d.cata.values, d.videomae.values)
    per_domain = {n: threshold_for(ens(d)[d.label.values == 0], BUDGET) for n, d in (("rwf_val", rwf), ("rlvs_val", rv))}
    t = max(per_domain.values())
    t2 = max(threshold_for(ens(d)[d.label.values == 0], 0.01) for d in (rwf, rv))
    res = {"data_source": "RWF validation + RLVS validation (threshold), RLVS test (read once); official RWF test not used",
           "budget": BUDGET, "per_domain_thresholds": per_domain, "default_threshold": t, "critical_threshold": max(t, t2),
           "ensemble": {"rwf_val": rates(ens(rwf), rwf.label.values, t), "rlvs_val": rates(ens(rv), rv.label.values, t),
                        "rlvs_test": rates(ens(rt), rt.label.values, t)},
           "cata_at_live_threshold": {"rlvs_test": rates(rt.cata.values, rt.label.values, CATA_LIVE)}}
    e, c = res["ensemble"]["rlvs_test"], res["cata_at_live_threshold"]["rlvs_test"]
    res["rule"] = {"false_alarms_at_most_12pct": e["false_alarm_rate"] <= 0.12, "recall_up_10pts_over_cata": e["recall"] >= c["recall"] + 0.10}
    res["decision"] = "on by default" if all(res["rule"].values()) else "stay optional"
    Path("outputs/results/violence_default_threshold.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

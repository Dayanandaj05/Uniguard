"""Violence ensemble with a threshold calibrated on the SITE's own normal footage (RLVS test stands in for a site).

violence_ensemble.json showed that the CATA+VideoMAE ensemble has far higher AUC but its RWF-validation threshold does not
transfer to RLVS (25% false alarms). Realistic fix: set the threshold on normal footage from the camera it runs on.
This script mimics that: split the RLVS test clips in halves (stratified, 100 random splits); the threshold is the
10% budget on the NORMAL clips of one half (the "site calibration footage", about 75 clips); recall and false alarms are
read on the other half. Written AFTER seeing violence_ensemble.json (disclosed).

RULE, fixed before running: the ensemble (and VideoMAE alone) is worth offering as an optional high-accuracy mode if, mean
over the splits, its recall is at least 10 points above CATA's at a false-alarm rate at most CATA's + 2 points.
Writes outputs/results/violence_site_calibration.json. Changes no live setting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for
from violence_ensemble import BUDGET, RUN, ensemble


def main() -> None:
    test = pd.read_csv(RUN / "rlvs_test.csv")
    y = test.label.values
    scores = {"cata": test.cata.values, "videomae": test.videomae.values, "ensemble": ensemble(test.cata.values, test.videomae.values)}
    res: dict = {"data_source": "RLVS test split (300 clips), half to calibrate the threshold, half to measure; 100 random splits",
                 "budget": BUDGET}
    for name, s in scores.items():
        rec, fa = [], []
        for tr, te in StratifiedShuffleSplit(100, test_size=0.5, random_state=0).split(s, y):
            t = threshold_for(s[tr][y[tr] == 0], BUDGET)
            rec.append((s[te][y[te] == 1] >= t).mean())
            fa.append((s[te][y[te] == 0] >= t).mean())
        res[name] = {"recall": float(np.mean(rec)), "recall_sd": float(np.std(rec)), "false_alarm_rate": float(np.mean(fa)),
                     "false_alarm_sd": float(np.std(fa))}
    res["rule"] = {n: bool(res[n]["recall"] >= res["cata"]["recall"] + 0.10 and res[n]["false_alarm_rate"] <= res["cata"]["false_alarm_rate"] + 0.02)
                   for n in ("ensemble", "videomae")}
    res["decision"] = "offer an optional high-accuracy mode" if any(res["rule"].values()) else "no change"
    Path("outputs/results/violence_site_calibration.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

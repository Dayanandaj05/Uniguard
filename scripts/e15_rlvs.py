"""E15 RLVS step: the DINOv2 candidate's false alarms and recall on RLVS test (rule in docs/IMPROVE_PLAN.md, E15).

Needs outputs of `e15_dinov2_ft.py evaluate` (which candidate) and cache/kaggle_runs/e15-rlvs-dino/out/rlvs_{val,test}_dino.csv.
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for
from e12_rlvs_ensemble import rates
from src.experts.violence_ensemble import ensemble

BUDGET, MAX_FA = 0.10, 0.12
RUNS = {"dino": (Path("cache/kaggle_runs/e15-rlvs-dino/out"), "e15_dinov2_ft"),
        "clip": (Path("cache/kaggle_runs/e15b-rlvs-clip/out"), "e15b_clip_ft")}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=list(RUNS), default="dino")
    RUN, tag = RUNS[ap.parse_args().model]
    e15 = json.loads(Path(sorted(glob.glob(f"outputs/experiments/*_{tag}/summary.json"))[-1]).read_text())
    e12 = json.loads(Path(sorted(glob.glob("outputs/experiments/*_e12_rlvs_ensemble/summary.json"))[-1]).read_text())
    cand = e15["gates"]["candidate"]
    score = (lambda d: d.dino.values) if cand == "ft" else (lambda d: ensemble(d.cata.values, d.dino.values))
    cata = {"val": pd.read_csv("cache/kaggle_runs/confirm-scores-val/out/rlvs_val.csv"),
            "test": pd.read_csv("cache/kaggle_runs/confirm-scores/out/rlvs_test.csv")}
    sets = {k: cata[k].merge(pd.read_csv(RUN / f"rlvs_{k}_dino.csv")[["path", "dino"]], on="path") for k in cata}
    for k, d in sets.items():
        assert len(d) >= 0.98 * len(cata[k]), (k, len(d))
    t = max(e15["scorers"][cand]["threshold"], threshold_for(score(sets["val"])[sets["val"].label.values == 0], BUDGET))
    test = rates(score(sets["test"]), sets["test"].label.values, t)
    clip = e12["ensemble"]["rlvs_test"]
    res = {"data_source": "RLVS validation (threshold) and test (read once); RWF test not read", "candidate": cand,
           "threshold": t, "rlvs_test": test, "clip_ensemble_rlvs_test": clip,
           "rule": {"false_alarms_at_most_12pct": test["false_alarm_rate"] <= MAX_FA,
                    "recall_not_below_clip_ensemble": test["recall"] >= clip["recall"]}}
    res["replace_clip_ensemble"] = bool(all(res["rule"].values()) and e15["gates"]["passes_e11_gates"]
                                        and e15["gates"]["recall_3pts_over_clip_ensemble"])
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "rlvs.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

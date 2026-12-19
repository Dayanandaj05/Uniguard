"""E13 SECOND TEST ACCESS: CATA + CLIP-CATA ensemble on the RWF-2000 test (plan frozen in docs/IMPROVE_PLAN.md, E13).

    python scripts/e13_second_test.py --confirm_second_test
Reads cache/kaggle_runs/e13-rwf-test-clip/out/rwf_test_clip.npz and the first final test's per-clip CATA scores. Writes
outputs/experiments/<date>_e13_second_test/summary.json and appends one line to outputs/results/test_access_log.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e12_rlvs_ensemble import clip_scores
from final_rwf_test import counts
from src.experts.violence_ensemble import ensemble

CATA_T = {"strict": 0.9590055942535402, "standard": 0.6910329461097718}


def auc_ci(y: np.ndarray, s: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            out.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--confirm_second_test", action="store_true", required=True)
    ap.parse_args()
    saved = torch.load("weights/cata_clip.pt", map_location="cpu", weights_only=False)
    c = clip_scores(Path("cache/kaggle_runs/e13-rwf-test-clip/out/rwf_test_clip.npz"), saved)
    s = pd.read_csv("cache/kaggle_runs/final-rwf-test/out/system_rwf_test.csv")[["path", "label", "cata"]]
    d = s.merge(c[["path", "label", "clipcata"]], on=["path", "label"], how="inner")
    assert len(d) == len(s) == 400, (len(d), len(s))
    y = d.label.values
    d["ens"] = ensemble(d.cata.values, d.clipcata.values)
    t = json.loads(Path("configs/clip_ensemble_thresholds.json").read_text())
    res = {"data_source": "RWF-2000 official val folder = our TEST set (400 clips); SECOND TEST ACCESS, model and thresholds frozen "
                          "beforehand (docs/IMPROVE_PLAN.md E13)", "n": len(d),
           "auc": {k: {"auc": float(roc_auc_score(y, d[k])), "ci95": auc_ci(y, d[k].values)}
                   for k in ("cata", "clipcata", "ens")},
           "ensemble": {p: {"threshold": t[p]["t1_potential"], **counts(y, d.ens.values >= t[p]["t1_potential"])}
                        for p in ("strict", "standard")},
           "cata": {p: {"threshold": CATA_T[p], **counts(y, d.cata.values >= CATA_T[p])} for p in ("strict", "standard")}}
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_e13_second_test")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    with open("outputs/results/test_access_log.csv", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},SECOND TEST ACCESS: CATA + CLIP-CATA ensemble (E13),,approved by Daya 20 Dec\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

"""E12: RLVS cross-dataset check of the CATA + CLIP-CATA ensemble; rule in docs/IMPROVE_PLAN.md (E12).

Needs cache/kaggle_runs/e12-rlvs-clip/out/rlvs_{val,test}_clip.npz (scripts/clip_feats_rlvs.py on Kaggle). No RWF test data.
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for
from src.experts.violence_ensemble import ensemble
from src.models.clip_cata import FeatureHead

CATA_LIVE, BUDGET, MAX_FA, MIN_GAIN = 0.6910329461097718, 0.10, 0.12, 0.10
FEATS = Path("cache/kaggle_runs/e12-rlvs-clip/out")


def clip_scores(npz: Path, saved: dict) -> pd.DataFrame:
    z = np.load(npz)
    x = ((z["feats"].astype(np.float32) - saved["mu"]) / saved["sd"]).astype(np.float32)
    m = ((z["motion"] - saved["motion_mu"]) / saved["motion_sd"]).astype(np.float32)
    probs = []
    for state in saved["states"]:
        head = FeatureHead(saved["variant"], d_in=x.shape[-1]).eval()
        head.load_state_dict(state)
        with torch.no_grad():
            probs.append(torch.sigmoid(head(torch.from_numpy(x), torch.from_numpy(m))[0]).numpy())
    return pd.DataFrame({"path": z["paths"], "label": z["labels"], "clipcata": np.mean(probs, 0)})


def rates(s: np.ndarray, y: np.ndarray, t: float) -> dict[str, float]:
    return {"recall": float((s[y == 1] >= t).mean()), "false_alarm_rate": float((s[y == 0] >= t).mean())}


def main() -> None:
    saved = torch.load("weights/cata_clip.pt", map_location="cpu", weights_only=False)
    cata = {"val": pd.read_csv("cache/kaggle_runs/confirm-scores-val/out/rlvs_val.csv"),
            "test": pd.read_csv("cache/kaggle_runs/confirm-scores/out/rlvs_test.csv")}
    sets = {}
    for k in ("val", "test"):
        c = clip_scores(FEATS / f"rlvs_{k}_clip.npz", saved)
        d = cata[k].merge(c[["path", "clipcata"]], on="path", how="inner")
        assert len(d) >= 0.98 * len(cata[k]), f"only {len(d)} of {len(cata[k])} RLVS {k} clips matched"
        sets[f"rlvs_{k}"] = d.assign(ens=ensemble(d.cata.values, d.clipcata.values))
    e9 = Path(sorted(glob.glob("outputs/experiments/*_e9_clip_cata"))[-1])
    v = np.load(e9 / "val_scores.npz")
    live = np.load("cache/kaggle_runs/cata-thresholds/out/cata_val_scores.npz")
    rwf = pd.DataFrame({"label": v["labels"], "cata": live["scores"], "clipcata": v["ensemble"]})
    sets["rwf_val"] = rwf.assign(ens=ensemble(rwf.cata.values, rwf.clipcata.values))
    per = {n: threshold_for(sets[n].ens.values[sets[n].label.values == 0], BUDGET) for n in ("rwf_val", "rlvs_val")}
    t = max(per.values())
    res = {"data_source": "RWF validation + RLVS validation (threshold), RLVS test read once; official RWF test not used",
           "budget": BUDGET, "per_domain_thresholds": per, "default_threshold": t,
           "n": {k: len(d) for k, d in sets.items()},
           "ensemble": {k: rates(d.ens.values, d.label.values, t) for k, d in sets.items()},
           "cata_at_live_threshold": {k: rates(d.cata.values, d.label.values, CATA_LIVE) for k, d in sets.items()}}
    e, c = res["ensemble"]["rlvs_test"], res["cata_at_live_threshold"]["rlvs_test"]
    res["rule"] = {"false_alarms_at_most_12pct": e["false_alarm_rate"] <= MAX_FA,
                   "recall_up_10pts_over_cata": e["recall"] >= c["recall"] + MIN_GAIN}
    res["decision"] = "eligible for default-on (Daya decides)" if all(res["rule"].values()) else "stay optional"
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_e12_rlvs_ensemble")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

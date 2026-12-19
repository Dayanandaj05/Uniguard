"""E11: fair retry of CLIP-based violence scoring; rule in docs/IMPROVE_PLAN.md (E11), fixed before results.

    python scripts/e11_clip_fair.py

Thresholds come from 10% of our RWF-validation non-fight clips for every scorer. Uses outputs of E9 (val scores,
cache/alarms_clip) and the live replay signals; the RWF test set is never opened.
"""
from __future__ import annotations

import glob
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BUDGET, MIN_GAIN, MEVA_MAX, TUNING_MAX = 0.10, 0.05, 1, 0.15
LIVE_STANDARD = 0.6910329461097718  # live Potential threshold at the standard preset


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> None:
    from sklearn.metrics import roc_auc_score

    from budget_sweep import threshold_for
    from replay_alarms import Cached
    from run_pipeline import alert_config
    from src.app.pipeline import analyse

    e9 = Path(sorted(glob.glob("outputs/experiments/*_e9_clip_cata"))[-1])
    v = np.load(e9 / "val_scores.npz")
    live_val = np.load("cache/kaggle_runs/cata-thresholds/out/cata_val_scores.npz")
    assert (live_val["labels"] == v["labels"]).all()
    y = v["labels"]
    val = {"live": live_val["scores"], "clip": v["ensemble"],
           "ensemble": 1 / (1 + np.exp(-(logit(live_val["scores"]) + logit(v["ensemble"])) / 2))}
    combine = {"live": lambda a, b: a, "clip": lambda a, b: b,
               "ensemble": lambda a, b: 1 / (1 + np.exp(-(logit(a) + logit(b)) / 2))}
    report: dict = {"data_source": "RWF-2000 validation (256, threshold + recall, in-sample), MEVA normal footage, distress "
                                   "tuning clips; test never opened", "budget": BUDGET, "scorers": {}}
    for name, s in val.items():
        thr = threshold_for(s[y == 0], BUDGET)
        report["scorers"][name] = {"val_auc": float(roc_auc_score(y, s)), "threshold": thr,
                                   "recall_at_budget": float((s[y == 1] >= thr).mean())}
    for name, rep in report["scorers"].items():
        meva = tun_normal_alert = tun_normal = 0
        for which in ("meva", "tuning"):
            for f in sorted(Path("cache/alarms", which).glob("*.json")):
                c = json.loads(f.read_text())
                clipscores = json.loads((Path("cache/alarms_clip") / which / f.name).read_text())["cata_clip"]
                scores = [float(combine[name](a, b)) for a, b in zip(c["cata"], clipscores)]
                cfg = replace(alert_config(), t1_potential=rep["threshold"], release_threshold=rep["threshold"] * 2 / 3)
                r = analyse(c, violence=lambda i, s=scores: (s[i], None), alert_cfg=cfg, fall_model=None,
                            suspicious=Cached(c["people"], 2.0, c["fps"], c["num_frames"]))
                n = sum(a["module"] == "Violence" for a in r["alerts"])
                if which == "meva":
                    meva += n
                elif c["label"] == 0:
                    tun_normal += 1
                    tun_normal_alert += n > 0
        rep.update(meva_violence_alerts=meva, tuning_normal_clip_alert_rate=tun_normal_alert / tun_normal)
    live = report["scorers"]["live"]
    best = max(("clip", "ensemble"), key=lambda k: report["scorers"][k]["val_auc"])
    b = report["scorers"][best]
    checks = {"recall_gain": b["recall_at_budget"] - live["recall_at_budget"] >= MIN_GAIN,
              "meva_alerts": b["meva_violence_alerts"] <= MEVA_MAX,
              "tuning_normal_rate": b["tuning_normal_clip_alert_rate"] <= TUNING_MAX}
    report["rule"] = {"candidate": best, **checks, "optional_mode_ok": all(checks.values())}
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_e11_clip_fair")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

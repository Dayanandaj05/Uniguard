"""E15: gates for the fine-tuned DINOv2-base violence scorer (E14 passed); rule in docs/IMPROVE_PLAN.md (E15).

    python scripts/e15_dinov2_ft.py signals    # window scores for the distress tuning clips and MEVA (resumable)
    python scripts/e15_dinov2_ft.py evaluate   # common 10% RWF-val budget, recall, MEVA and tuning alerts, replacement check

Validation scores are the ones the E14 Kaggle run saved (epoch picked on validation). The RWF test set is never read.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

RUN = Path("cache/kaggle_runs/e14-ft-dinov2/out")
SIGNALS = Path("cache/alarms_dino")
BUDGET, MIN_GAIN, MEVA_MAX, TUNING_MAX, OVER_CLIP = 0.10, 0.05, 1, 0.15, 0.03


def weights() -> list[Path]:
    return sorted(RUN.glob("dinov2_base_b2_s*.pt"))


def signals() -> None:
    import torch

    from alarm_signals import meva_video
    from e9_clip_cata import clip_scores_for
    from src.models.vit_cata import VitCataScorer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    scorer = VitCataScorer(weights(), device)
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        tuning = {Path(r["clip"]).stem: Path("cache/distress/clips") / r["clip"]
                  for r in csv.DictReader(fh) if r["split"] == "tuning"}
    for which in ("tuning", "meva"):
        (SIGNALS / which).mkdir(parents=True, exist_ok=True)
        files = sorted(Path("cache/alarms", which).glob("*.json"))
        for n, f in enumerate(files, 1):
            target = SIGNALS / which / f.name
            if target.is_file():
                continue
            c = json.loads(f.read_text())
            video = tuning[f.stem] if which == "tuning" else meva_video(c["path"])
            target.write_text(json.dumps({"dino": clip_scores_for(video, c["num_frames"], c["fps"], scorer)}))
            print(which, n, len(files), f.stem, flush=True)


def evaluate() -> None:
    import glob

    from sklearn.metrics import roc_auc_score

    from budget_sweep import threshold_for
    from replay_alarms import Cached
    from run_pipeline import alert_config
    from src.app.pipeline import analyse
    from src.experts.violence_ensemble import ensemble

    vals = [np.load(f) for f in sorted(RUN.glob("*_val.npz"))]
    live = np.load("cache/kaggle_runs/cata-thresholds/out/cata_val_scores.npz")
    y = vals[0]["labels"]
    assert (live["labels"] == y).all()
    dino = np.mean([v["scores"] for v in vals], 0)
    val = {"live": live["scores"], "dino": dino, "dino_ensemble": ensemble(live["scores"], dino)}
    combine = {"live": lambda a, b: a, "dino": lambda a, b: b, "dino_ensemble": lambda a, b: float(ensemble(a, b))}
    report: dict = {"data_source": "RWF-2000 validation (256, threshold + recall, in-sample), MEVA normal footage, distress tuning "
                                   "clips; RWF test never read", "budget": BUDGET, "scorers": {}}
    for name, s in val.items():
        thr = threshold_for(s[y == 0], BUDGET)
        report["scorers"][name] = {"val_auc": float(roc_auc_score(y, s)), "threshold": thr,
                                   "recall_at_budget": float((s[y == 1] >= thr).mean())}
    for name, rep in report["scorers"].items():
        meva = tun_alert = tun_n = 0
        for which in ("meva", "tuning"):
            for f in sorted(Path("cache/alarms", which).glob("*.json")):
                c = json.loads(f.read_text())
                d = json.loads((SIGNALS / which / f.name).read_text())["dino"]
                scores = [combine[name](a, b) for a, b in zip(c["cata"], d)]
                cfg = replace(alert_config(), t1_potential=rep["threshold"], release_threshold=rep["threshold"] * 2 / 3)
                r = analyse(c, violence=lambda i, s=scores: (s[i], None), alert_cfg=cfg, fall_model=None,
                            suspicious=Cached(c["people"], 2.0, c["fps"], c["num_frames"]))  # 2.0: suspicious module off
                n = sum(a["module"] == "Violence" for a in r["alerts"])
                if which == "meva":
                    meva += n
                elif c["label"] == 0:
                    tun_n += 1
                    tun_alert += n > 0
        rep.update(meva_violence_alerts=meva, tuning_normal_clip_alert_rate=tun_alert / tun_n)
    e11 = json.loads(Path(sorted(glob.glob("outputs/experiments/*_e11_clip_fair/summary.json"))[-1]).read_text())
    clip_recall = e11["scorers"]["ensemble"]["recall_at_budget"]
    best = max(("dino", "dino_ensemble"), key=lambda k: report["scorers"][k]["val_auc"])
    b, lv = report["scorers"][best], report["scorers"]["live"]
    gates = {"recall_gain_over_live": b["recall_at_budget"] - lv["recall_at_budget"] >= MIN_GAIN,
             "meva_alerts": b["meva_violence_alerts"] <= MEVA_MAX,
             "tuning_normal_rate": b["tuning_normal_clip_alert_rate"] <= TUNING_MAX}
    report["gates"] = {"candidate": best, **gates, "passes_e11_gates": all(gates.values()),
                       "clip_ensemble_recall": clip_recall,
                       "recall_3pts_over_clip_ensemble": b["recall_at_budget"] >= clip_recall + OVER_CLIP}
    report["next"] = ("RLVS check needed before replacing the CLIP ensemble" if all(gates.values())
                      and report["gates"]["recall_3pts_over_clip_ensemble"] else "CLIP ensemble stays")
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_e15_dinov2_ft")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["signals", "evaluate"])
    {"signals": signals, "evaluate": evaluate}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()

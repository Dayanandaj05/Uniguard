"""E15: gates for the fine-tuned DINOv2-base violence scorer (E14 passed); rule in docs/IMPROVE_PLAN.md (E15).

    python scripts/e15_dinov2_ft.py signals [--model dino|clip]   # window scores for tuning clips and MEVA (resumable)
    python scripts/e15_dinov2_ft.py evaluate [--model dino|clip]  # common 10% RWF-val budget, gates, replacement check
    python scripts/e15_dinov2_ft.py parity --model clip           # local scores vs the Kaggle validation scores (6 clips)
dino = E15 (DINOv2-base), clip = E15b (CLIP ViT-B/16); both from E14.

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

MODELS = {"dino": (Path("cache/kaggle_runs/e14-ft-dinov2/out"), "dinov2_base_b2_s*.pt", Path("cache/alarms_dino"), "e15_dinov2_ft"),
          "clip": (Path("cache/kaggle_runs/e14-ft-clip/out"), "clip_b16_b2_s*.pt", Path("cache/alarms_clipft"), "e15b_clip_ft")}
RUN, PATTERN, SIGNALS, TAG = MODELS["dino"]
BUDGET, MIN_GAIN, MEVA_MAX, TUNING_MAX, OVER_CLIP = 0.10, 0.05, 1, 0.15, 0.03


def weights() -> list[Path]:
    return sorted(RUN.glob(PATTERN))


def parity() -> None:
    """Score 6 validation clips locally and compare with the scores the Kaggle run saved (fails loudly on a mismatch)."""
    import torch

    from preprocess_rwf import motion_energy
    from src.models.vit_cata import VitCataScorer
    from train_cata import load_small, rwf_items

    scorer = VitCataScorer(weights(), "mps" if torch.backends.mps.is_available() else "cpu")
    val = rwf_items(Path("cache/uniguard_out/splits/rwf_split.csv"), Path("cache/pack_val/rwf_val_clips"))["val"]
    kaggle = np.mean([np.load(f)["scores"] for f in sorted(RUN.glob("*_val.npz"))], 0)
    diffs = []
    for i in (0, 1, 50, 120, 200, 255):
        rgb = load_small(val[i][0])
        diffs.append(abs(scorer(rgb, motion_energy(rgb))[0] - float(kaggle[i])))
    print("parity max abs diff", max(diffs))
    assert max(diffs) < 0.02, diffs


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
            target.write_text(json.dumps({"score": clip_scores_for(video, c["num_frames"], c["fps"], scorer)}))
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
    val = {"live": live["scores"], "ft": dino, "ft_ensemble": ensemble(live["scores"], dino)}
    combine = {"live": lambda a, b: a, "ft": lambda a, b: b, "ft_ensemble": lambda a, b: float(ensemble(a, b))}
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
                sig = json.loads((SIGNALS / which / f.name).read_text())
                d = sig.get("score", sig.get("dino"))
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
    best = max(("ft", "ft_ensemble"), key=lambda k: report["scorers"][k]["val_auc"])
    b, lv = report["scorers"][best], report["scorers"]["live"]
    gates = {"recall_gain_over_live": b["recall_at_budget"] - lv["recall_at_budget"] >= MIN_GAIN,
             "meva_alerts": b["meva_violence_alerts"] <= MEVA_MAX,
             "tuning_normal_rate": b["tuning_normal_clip_alert_rate"] <= TUNING_MAX}
    report["gates"] = {"candidate": best, **gates, "passes_e11_gates": all(gates.values()),
                       "clip_ensemble_recall": clip_recall,
                       "recall_3pts_over_clip_ensemble": b["recall_at_budget"] >= clip_recall + OVER_CLIP}
    report["next"] = ("RLVS check needed before replacing the CLIP ensemble" if all(gates.values())
                      and report["gates"]["recall_3pts_over_clip_ensemble"] else "CLIP ensemble stays")
    report["model"] = TAG
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_{TAG}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["signals", "evaluate", "parity"])
    ap.add_argument("--model", choices=list(MODELS), default="dino")
    a = ap.parse_args()
    global RUN, PATTERN, SIGNALS, TAG
    RUN, PATTERN, SIGNALS, TAG = MODELS[a.model]
    {"signals": signals, "evaluate": evaluate, "parity": parity}[a.cmd]()


if __name__ == "__main__":
    main()

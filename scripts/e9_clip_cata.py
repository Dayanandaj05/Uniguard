"""E9: CLIP-CATA as a violence scorer, judged by the live false-alarm procedure.

    python scripts/e9_clip_cata.py train      # 3 heads on cached CLIP features -> weights/cata_clip.pt
    python scripts/e9_clip_cata.py signals    # CLIP-CATA window scores for the distress tuning clips and MEVA
    python scripts/e9_clip_cata.py evaluate   # thresholds by budget, recall on RWF validation, MEVA replay

Plan and adoption rule: docs/IMPROVE_PLAN.md (E9). Uses our RWF train / validation split only; the test set is never
read. Writes outputs/experiments/<date>_e9_clip_cata/.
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

FEATURES = Path("cache/kaggle_runs/e5-backbones/out/feats_clip_b16.npz")
BASE = Path("cache/uniguard_out")
SIGNALS = Path("cache/alarms_clip")
OUT = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_e9_clip_cata")
MIN_AUC, MIN_RECALL_GAIN, MEVA_SLACK = 0.932, 0.05, 1
SEEDS = (0, 1, 2)


def train() -> None:
    """Three CATA heads on frozen CLIP features, seeds 0 to 2, epoch picked on our validation split."""
    import pandas as pd
    import torch
    from sklearn.metrics import roc_auc_score

    from train_violence_backbones import align, train_head

    z = np.load(BASE / "rwf_features" / "train.npz")  # official train only; test.npz is never opened
    paths = [str(p) for p in z["paths"]]
    split = pd.read_csv(BASE / "splits" / "rwf_split.csv").set_index("path")["split"]
    sp = np.array([split[p] for p in paths])
    tr, va = sp == "train", sp == "val"
    zf = np.load(FEATURES)
    X = align(zf["paths"], zf["feats"], paths).astype(np.float32)
    M, y = z["motion"].astype(np.float32), z["labels"].astype(np.float32)
    runs = [train_head(X, M, y, tr, va, "cata", s) for s in SEEDS]
    scores = np.stack([r["val_scores"] for r in runs])
    ens = scores.mean(0)
    per_seed = [float(roc_auc_score(y[va], s)) for s in scores]
    e5 = json.loads(next(Path("outputs/experiments").glob("*_e5_backbones/summary.json")).read_text())
    e5_seed = e5["runs"]["clip_b16/cata"]["seed_val_auc"]
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"states": [r["state"] for r in runs], "variant": "cata", "mu": runs[0]["mu"], "sd": runs[0]["sd"],
                "motion_mu": runs[0]["motion_mu"], "motion_sd": runs[0]["motion_sd"], "seeds": list(SEEDS),
                "data_source": "RWF-2000 official train folder: our train split; epoch chosen on our validation split"},
               "weights/cata_clip.pt")
    np.savez(OUT / "val_scores.npz", paths=np.array(paths)[va], labels=y[va].astype(int), ensemble=ens, per_seed=scores)
    summary = {"data_source": "RWF-2000 our validation split (256 clips); test never opened",
               "seed_val_auc": per_seed, "e5_seed_val_auc": e5_seed,
               "matches_e5": bool(np.allclose(per_seed, e5_seed, atol=1e-6)),
               "ensemble_val_auc": float(roc_auc_score(y[va], ens)), "best_epochs": [r["best_epoch"] for r in runs]}
    (OUT / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def clip_scores_for(video: Path, num_frames: int, fps: float, scorer) -> list[float]:
    """CLIP-CATA probability per window, reading frames the way alarm_signals.py does."""
    import cv2

    from false_alarms import window_frames
    from preprocess_rwf import motion_energy
    from src.features.windows import sample_indices, window_bounds

    out = []
    for s, e in window_bounds(num_frames, fps):
        rgb = np.stack([cv2.resize(f, (224, 224)) for f in window_frames(video, [s + int(j) for j in sample_indices(e - s)])])
        out.append(scorer(rgb, motion_energy(rgb))[0])
    return out


def signals() -> None:
    """Window scores of the CLIP-CATA scorer for every cached tuning clip and MEVA video (resumable)."""
    import torch

    from alarm_signals import meva_video
    from src.models.clip_cata import ClipCata

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    scorer = ClipCata("weights/cata_clip.pt", device)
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
            target.write_text(json.dumps({"cata_clip": clip_scores_for(video, c["num_frames"], c["fps"], scorer)}))
            print(which, n, len(files), f.stem, flush=True)


def evaluate() -> None:
    """Budget thresholds from the normal tuning clips, recall on RWF validation, MEVA violence alerts."""
    from budget_sweep import threshold_for
    from replay_alarms import Cached
    from run_pipeline import alert_config
    from tune_alarms import persistent
    from sklearn.metrics import roc_auc_score

    from src.app.pipeline import analyse

    v = np.load(OUT / "val_scores.npz")
    sweep = {round(r["budget"], 2): r for r in json.loads(Path("outputs/results/alarm_budget_sweep.json").read_text())["rows"]}
    tuning = {f.stem: json.loads(f.read_text()) for f in sorted(Path("cache/alarms/tuning").glob("*.json"))}
    clip = {w: {f.stem: json.loads(f.read_text())["cata_clip"] for f in sorted((SIGNALS / w).glob("*.json"))}
            for w in ("tuning", "meva")}
    normal = [k for k, c in tuning.items() if c["label"] == 0]
    norm_scores = np.array([persistent(clip["tuning"][k]) for k in normal])
    fights = v["ensemble"][v["labels"] == 1]
    report: dict = {"data_source": "CLIP-CATA scores: RWF-2000 validation (256), distress tuning clips, MEVA normal footage",
                    "ensemble_val_auc": float(roc_auc_score(v["labels"], v["ensemble"])), "budgets": {}}
    for budget in (0.05, 0.10):
        thr = threshold_for(norm_scores, budget)
        live = sweep[round(budget, 2)]["violence"]
        row = {"clip_threshold": thr, "clip_recall_rwf_val": float((fights >= thr).mean()),
               "clip_normal_clip_rate": float((norm_scores >= thr).mean()),
               "live_threshold": live["threshold"], "live_recall_rwf_val": live["recall"]}
        for which in ("meva", "tuning"):
            counts = {"clip": 0, "live": 0}
            for f in sorted(Path("cache/alarms", which).glob("*.json")):
                c = json.loads(f.read_text())
                for name, scores, t1 in (("clip", clip[which][f.stem], thr), ("live", c["cata"], live["threshold"])):
                    cfg = replace(alert_config(), t1_potential=t1, release_threshold=t1 * 2 / 3)
                    r = analyse(c, violence=lambda i, s=scores: (s[i], None), alert_cfg=cfg, fall_model=None,
                                suspicious=Cached(c["people"], 2.0, c["fps"], c["num_frames"]))  # 2.0: suspicious off
                    counts[name] += sum(a["module"] == "Violence" for a in r["alerts"])
            row[f"violence_alerts_{which}"] = counts
        report["budgets"][f"{budget:.2f}"] = row
    std = report["budgets"]["0.10"]
    checks = {"val_auc": report["ensemble_val_auc"] >= MIN_AUC,
              "recall_gain": std["clip_recall_rwf_val"] - std["live_recall_rwf_val"] >= MIN_RECALL_GAIN,
              "meva_alerts": std["violence_alerts_meva"]["clip"] <= std["violence_alerts_meva"]["live"] + MEVA_SLACK}
    report["rule_standard_budget"] = checks | {"optional_mode_ok": all(checks.values())}
    normals = v["ensemble"][v["labels"] == 0]
    thresholds = {name: {"t1_potential": report["budgets"][b]["clip_threshold"],
                         "t2_critical": max(threshold_for(normals, 0.01), report["budgets"][b]["clip_threshold"])}
                  for name, b in (("standard", "0.10"), ("strict", "0.05"))}
    report["proposed_thresholds"] = thresholds
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    if report["rule_standard_budget"]["optional_mode_ok"]:  # only a scorer that passed its rule gets a config file
        Path("configs/clip_cata_thresholds.json").write_text(json.dumps(
            {"data_source": "E9: Potential at 10% (standard) / 5% (strict) of normal tuning clips; Critical = 1% of RWF-val "
                            "normal clips", **thresholds}, indent=2))
        print("wrote configs/clip_cata_thresholds.json")
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "signals", "evaluate"])
    {"train": train, "signals": signals, "evaluate": evaluate}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()

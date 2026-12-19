"""Fit the adopted fall ensemble (forest + 1D-CNN) on all training clips and set its thresholds.

Thresholds come from pooled leave-one-group-out scores of non-fall clips (5% strict, 10% standard), the same
false-alarm-budget rule as the other modules. Writes cache/fall/fall_classifier_seq.joblib and
outputs/results/fall_sequence_thresholds.json. Run after fall_sequence_cauca.py adopted the model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for
from fall_sequence_model import LE2I, OLD, SEEDS, cnn_scores, load, train_cnn
from src.person.fall_classifier import clip_features, clip_score
from src.person.fall_sequence import FallEnsemble, sequence
from src.person.pose_rules import load_pose_rules_config
import csv


def main() -> None:
    cfg = load_pose_rules_config()
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        subject = {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}
    clips = load(OLD) + load([LE2I])
    groups = np.array([subject.get(c["path"], f"le2i_{c.get('subject')}") for c in clips])
    seqs = [sequence(c["tracks"], c["fps"], cfg) for c in clips]
    feats = [clip_features(c, cfg) for c in clips]
    keep = [i for i in range(len(clips)) if seqs[i] is not None and feats[i]]
    y, g = np.array([clips[i]["label"] for i in keep]), groups[keep]
    X, F = np.stack([seqs[i] for i in keep]), np.stack([feats[i][0] for i in keep])
    mk = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42)
    oof = np.zeros(len(keep))
    for grp in np.unique(g):
        te, tr = np.where(g == grp)[0], np.where(g != grp)[0]
        rf = mk().fit(F[tr], y[tr])
        oof[te] = (rf.predict_proba(F[te])[:, 1] + cnn_scores([train_cnn(X[tr], y[tr], s) for s in SEEDS], X[te])) / 2
    thr = {f"{int(b * 100)}pct": threshold_for(oof[y == 0], b) for b in (0.05, 0.10)}
    rec = {k: float((oof[y == 1] >= t).mean()) for k, t in thr.items()}
    rf = mk().fit(F, y)
    nets = [train_cnn(X, y, s) for s in SEEDS]
    ens = FallEnsemble(rf, [n.state_dict() for n in nets])
    joblib.dump({"model": ens, "threshold": thr["10pct"]}, "cache/fall/fall_classifier_seq.joblib")
    out = {"data_source": "pooled leave-one-group-out scores, UR Fall + GMDCSA24 + Le2i", "thresholds": thr,
           "oof_recall": rec, "n": int(len(y))}
    Path("outputs/results/fall_sequence_thresholds.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

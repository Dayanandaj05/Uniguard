"""E5: full system vs each single expert (abnormal vs normal) with frozen thresholds.

`heldout` mode scores the held-out fall clips locally, using keypoints from test_keypoints.py.
`compare()` is shared with final_rwf_test.py. Each output file is written once.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.fusion.alerts import load_alerts_config
from src.person.pose_rules import load_pose_rules_config
from train_fusion import COLUMNS, fall_score

OWN_THRESHOLD_FILES = "cache/uniguard_out/results/e1_attn_seed{}.json"
VIDEOMAE_THRESHOLD = 0.985  # max-F1 on RWF validation (outputs/results/e2_videomae_summary.json)


def compare(df: pd.DataFrame, fusion: Any) -> dict[str, Any]:
    """Metrics per expert, the max rule and fusion on a frame holding the five fusion inputs and labels."""
    t1 = load_alerts_config().t1_potential
    own_t = float(np.mean([json.loads(Path(OWN_THRESHOLD_FILES.format(s)).read_text())["val"]["threshold"]
                           for s in (0, 1, 2)]))
    fused = fusion.predict_proba(df[COLUMNS].to_numpy(float))
    systems = {"own_violence": (df.own, own_t), "videomae": (df.pretrained, VIDEOMAE_THRESHOLD),
               "fall_rule": (df.fall, 1e-9), "max_rule": (np.maximum(df.own, df.fall), t1),
               "fusion": (fused, t1), "fusion_or_fall": (np.maximum(fused, (df.fall > 0).astype(float)), t1)}
    return {name: metrics(df.label.to_numpy(), np.asarray(score), thr) for name, (score, thr) in systems.items()}


def metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict[str, Any]:
    """AUC plus thresholded metrics."""
    p = (score >= thr).astype(int)
    return {"auc": float(roc_auc_score(y, score)), "threshold": float(thr), "accuracy": float((p == y).mean()),
            "precision": float(precision_score(y, p, zero_division=0)),
            "recall": float(recall_score(y, p, zero_division=0)), "f1": float(f1_score(y, p, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keypoints", required=True, help="falls/ folder from test_keypoints.py")
    ap.add_argument("--raw", default="cache/distress/clips")
    ap.add_argument("--out", default="outputs/results/system_heldout_falls.json")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: the held-out evaluation is run once.")
    import torch

    from fusion_features import all_frames, person_count, videomae_scorer
    from src.features.runtime import ViolenceScorer, read_windows
    from src.features.windows import sample_indices, window_bounds
    from src.fusion.category import CategoryFusion

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    scorer, pretrained, cfg = ViolenceScorer(), videomae_scorer(device), load_pose_rules_config()
    rows = []
    for f in sorted(Path(a.keypoints).glob("*.json")):
        d = json.loads(f.read_text())
        video = Path(a.raw) / d["path"]
        bounds = window_bounds(d["num_frames"], d["fps"])
        feats, frames = [scorer.features(w) for w in read_windows(video, bounds)], all_frames(video)
        rows.append({"path": d["path"], "label": int(d["label"]),
                     "own": max(scorer.score(*x)[0] for x in feats),
                     "pretrained": max(pretrained([frames[s + int(j)] for j in sample_indices(e - s)])
                                       for s, e in bounds),
                     "fall": fall_score(f, cfg), "motion": float(np.mean([x[1].mean() for x in feats])),
                     "person_count": person_count(d["boxes"])})
        print(len(rows), d["path"], flush=True)
    df = pd.DataFrame(rows)
    result = {"data_source": "held-out GMDCSA24 subjects 1 and 4 (staged falls vs daily activity)",
              "n": len(df), "falls": int(df.label.sum()), "systems": compare(df, CategoryFusion.load("cache/fusion/category_fusion.joblib"))}
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

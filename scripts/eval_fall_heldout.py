"""ONE run of the frozen fall rule and fall classifier on CAUCAFall. Refuses to overwrite."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.person.fall_classifier import FEATURES, clip_features, clip_score
from src.person.pose_rules import load_pose_rules_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--out", default="outputs/results/fall_heldout_cauca.json")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: the held-out evaluation is run once.")
    cfg, saved = load_pose_rules_config(), joblib.load("cache/fall/fall_classifier.joblib")
    clips = [json.loads(f.read_text()) for f in sorted(Path(a.keypoints).glob("*.json"))]
    y = np.array([c["label"] for c in clips])
    scores = {"classifier": (np.array([clip_score(saved["model"], c, cfg) for c in clips]), saved["threshold"]),
              "rule": (np.array([max((f[FEATURES.index("rule_score")] for f in clip_features(c, cfg)), default=0.0)
                                 for c in clips]), 1e-9)}
    result = {"data_source": "CAUCAFall v4 (held out)", "n": len(clips), "falls": int(y.sum())}
    for name, (s, t) in scores.items():
        p = s >= t
        result[name] = {"auc": float(roc_auc_score(y, s)), "precision": float(precision_score(y, p)),
                        "recall": float(recall_score(y, p)), "f1": float(f1_score(y, p)),
                        "confusion_matrix": confusion_matrix(y, p).tolist(),
                        "false_positives_by_activity": sorted(c["activity"] for c, q in zip(clips, p) if q and not c["label"])}
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

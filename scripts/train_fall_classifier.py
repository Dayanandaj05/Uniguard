"""Train the fall classifier, leave-one-subject-out, on all clips already used (UR Fall, GMDCSA24).

GMDCSA24 subjects 1 and 4 were the rule's held-out set; having been seen, they are training data now.
The new held-out set is CAUCAFall (scripts/eval_fall_heldout.py).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.person.fall_classifier import FEATURES, clip_features, clip_score
from src.person.pose_rules import load_pose_rules_config

FOLDERS = ("cache/distress_keypoints/fall_tuning", "cache/distress_keypoints/heldout/falls")
MODELS = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
          "forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                                   random_state=42)}


def main() -> None:
    cfg = load_pose_rules_config()
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        subject = {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}
    clips = [json.loads(f.read_text()) for d in FOLDERS for f in sorted(Path(d).glob("*.json"))]
    y = np.array([c["label"] for c in clips])
    groups = np.array([subject[c["path"]] for c in clips])
    usable = [clip_features(c, cfg) for c in clips]
    report, oof_all = {}, {}
    for name, make in MODELS.items():
        oof = np.zeros(len(clips))
        for g in np.unique(groups):
            fit = [i for i in range(len(clips)) if groups[i] != g and usable[i]]
            model = make().fit(np.stack([usable[i][0] for i in fit]), y[fit])
            for i in np.where(groups == g)[0]:
                oof[i] = clip_score(model, clips[i], cfg)
        oof_all[name] = oof
        report[name] = {"auc": float(roc_auc_score(y, oof))}
    best = max(report, key=lambda k: report[k]["auc"])
    oof = oof_all[best]
    threshold = float(np.quantile(oof[y == 1], 0.10, method="lower"))  # keeps about 90% recall
    rule = np.array([max((f[FEATURES.index("rule_score")] for f in u), default=0.0) for u in usable])
    for name, pred in (("classifier", oof >= threshold), ("rule_in_sample", rule > 0)):
        report[name] = {"recall": float(pred[y == 1].mean()), "precision": float(y[pred].mean()),
                        "false_positive_rate": float(pred[y == 0].mean())}
    main_fit = [i for i in range(len(clips)) if usable[i]]
    model = MODELS[best]().fit(np.stack([usable[i][0] for i in main_fit]), y[main_fit])
    Path("cache/fall").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, "cache/fall/fall_classifier.joblib")
    result = {"data_source": "UR Fall + GMDCSA24 (leave one subject / source out)", "n": len(clips),
              "falls": int(y.sum()), "groups": sorted(set(groups.tolist())), "chosen": best,
              "threshold": threshold, "features": list(FEATURES), **report}
    Path("outputs/results/fall_classifier_cv.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

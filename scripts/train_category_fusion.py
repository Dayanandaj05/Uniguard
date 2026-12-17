"""Fit category-wise fusion on RWF validation, choose alert thresholds with the distress tuning clips added.

Violence rows are scored out-of-fold (grouped by source video). No test or held-out data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.fusion.alerts import select_thresholds_for_recall
from src.fusion.category import CategoryFusion
from src.person.pose_rules import load_pose_rules_config
from train_fusion import COLUMNS, fall_score

F = Path("cache/fusion/features_ft")  # pretrained = our fine-tuned VideoMAE (score_finetuned.py)


def main() -> None:
    df = pd.read_csv(F / "features.csv")
    cfg = load_pose_rules_config()
    df["fall"] = [fall_score(F / f, cfg) for f in df.tracks_file]
    X, y = df[COLUMNS].to_numpy(float), df.label.to_numpy()
    rwf = (df.source == "rwf").to_numpy()
    oof = np.full(len(df), np.nan)
    idx = np.where(rwf)[0]
    for tr, va in StratifiedGroupKFold(5).split(X[idx], y[idx], df.group.to_numpy()[idx]):
        oof[idx[va]] = CategoryFusion().fit(X[idx[tr]], y[idx[tr]]).predict_proba(X[idx[va]])
    model = CategoryFusion().fit(X[idx], y[idx])
    oof[~rwf] = model.predict_proba(X[~rwf])  # these rows were not used in the fit
    t1, t2 = select_thresholds_for_recall(y, oof, target_recall=0.8)
    levels = {}
    for name, t in (("t1", t1), ("t2", t2)):
        p = oof >= t
        levels[name] = {"threshold": float(t), "recall": float(p[y == 1].mean()),
                        "precision": float(y[p].mean()), "false_positive_rate": float(p[y == 0].mean())}
    result = {"data_source": "rwf2000_val (fit, out-of-fold) + distress_tuning", "n": len(df),
              "auc": {"violence": float(roc_auc_score(y[rwf], oof[rwf])),
                      "distress": float(roc_auc_score(y[~rwf], oof[~rwf])),
                      "pooled": float(roc_auc_score(y, oof))},
              "weights": {"own_logit": float(model.clf.coef_[0, 0]), "videomae_logit": float(model.clf.coef_[0, 1]),
                          "intercept": float(model.clf.intercept_[0])},
              "alert_levels": levels,
              "videomae_alone_violence_auc": float(roc_auc_score(y[rwf], X[rwf, 1])),
              "note": "Optimistic: the fine-tuned epoch was picked on these validation clips; experts and fall thresholds were selected on these clips."}
    joblib.dump(model, "cache/fusion/category_fusion_ft.joblib")
    Path("outputs/results/category_fusion_ft_cv.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Can a different fall model recover recall at the 5% false-alarm budget?  Leave-one-subject-out only.

Rule, fixed before running: adopt a candidate only if its recall at 5% false alarms beats the current
model (random forest, base features) by at least 0.10. Several candidates are compared on the same
clips, so the winner's figure is somewhat optimistic.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.person.fall_classifier import track_features
from src.person.pose_rules import load_pose_rules_config
from train_fall_classifier import FOLDERS
from tune_alarms import BUDGET, threshold_at_budget


def extra_features(track: np.ndarray, fps: float, conf: float) -> np.ndarray:
    """Head and shoulder motion in torso lengths: how far down, how fast, and how still afterwards."""
    t = np.asarray(track, dtype=np.float64)
    vis = t[..., 2] >= conf

    def mid(ids: list[int]) -> np.ndarray:
        n = vis[:, ids].sum(1)
        pts = np.where(vis[:, ids, None], t[:, ids, :2], 0.0).sum(1)
        return np.where(n[:, None] > 0, pts / np.maximum(n, 1)[:, None], np.nan)

    sh, hip, head = mid([5, 6]), mid([11, 12]), mid([0, 1, 2, 3, 4])
    length = np.linalg.norm(sh - hip, axis=1)
    torso = float(np.nanpercentile(length, 75)) if np.isfinite(length).any() else 1.0
    torso = torso or 1.0
    out = []
    for point in (head, sh):
        y = point[np.isfinite(point[:, 1]), 1] / torso
        if len(y) < 4:
            out += [0.0, 0.0, 0.0, 0.0]
            continue
        k = max(1, int(round(fps * 0.4)))
        speed = (y[k:] - y[:-k]) / (k / fps) if len(y) > k else np.zeros(1)
        tail = y[-max(2, int(fps)):]
        out += [y[-1] - y[0], float(speed.max()), float(tail.std()), float(tail.mean() - y.min())]
    short = np.nanmin(length) / torso if np.isfinite(length).any() else 1.0
    return np.array(out + [short, float(vis.sum(1).mean() / 17)])


def clip_matrix(clip: dict, cfg: dict, extra: bool) -> np.ndarray:
    rows = []
    # most visible track first, as in the deployed training
    for t in sorted(clip["tracks"], key=lambda k: -(np.asarray(k)[..., 2] >= cfg["conf_min"]).sum()):
        base = track_features(np.asarray(t, dtype=float), clip["fps"], cfg)
        if base is None:
            continue
        rows.append(np.concatenate([base, extra_features(t, clip["fps"], cfg["conf_min"])]) if extra else base)
    return np.stack(rows) if rows else np.zeros((0, 1))


MODELS = {
    "forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                             random_state=42),
    "extra_trees": lambda: ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                                random_state=42),
    "boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                       random_state=42),
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "svm": lambda: make_pipeline(StandardScaler(), SVC(C=2.0, probability=True, class_weight="balanced",
                                                       random_state=42)),
}


def main() -> None:
    cfg = load_pose_rules_config()
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        subject = {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}
    clips = [json.loads(f.read_text()) for d in FOLDERS for f in sorted(Path(d).glob("*.json"))]
    y = np.array([c["label"] for c in clips])
    groups = np.array([subject[c["path"]] for c in clips])
    report: dict = {"data_source": "UR Fall + GMDCSA24, leave one subject / source out", "budget": BUDGET,
                    "candidates": {}}
    for extra in (False, True):
        X = [clip_matrix(c, cfg, extra) for c in clips]
        for name, make in MODELS.items():
            oof = np.zeros(len(clips))
            for g in np.unique(groups):
                fit = [i for i in range(len(clips)) if groups[i] != g and len(X[i])]
                # one example per clip (its most visible track), as in the deployed training
                model = make().fit(np.stack([X[i][0] for i in fit]), y[fit])
                for i in np.where((groups == g))[0]:
                    oof[i] = model.predict_proba(X[i])[:, 1].max() if len(X[i]) else 0.0
            t = threshold_at_budget(oof[y == 0], 0.0)
            key = f"{name}{'+motion' if extra else ''}"
            report["candidates"][key] = {"auc": float(roc_auc_score(y, oof)), "threshold": t,
                                         "recall": float((oof[y == 1] >= t).mean()),
                                         "false_alarm_rate": float((oof[y == 0] >= t).mean())}
            print(key, report["candidates"][key], flush=True)
    Path("outputs/results/fall_model_compare.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

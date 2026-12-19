"""Does fusing the per-person score with the scene (CATA) score find more UCF-Crime events than either alone?

Per UCF validation video (the 20% of train that set the person threshold; the person model never saw them, CATA never
saw UCF): person score = highest per-person score (as live), scene score = highest CATA score over the 32 segments.
Candidates: person alone, scene alone, logistic regression on [logit(person), logit(scene)]. The logistic model is
scored out of fold (5-fold, repeated 20 times with different splits, mean reported) because the validation set is the
only data with both scores and the labels. All candidates are read at the same operating point: the threshold that lets
10% of the validation NORMAL videos through (the live standard budget), recall on anomalous videos.

ADOPTION RULE, fixed before the scene scores were downloaded:
  fused recall at 10% false alarms >= max(person alone, scene alone) + 10 points, and fused AUC >= both single AUCs.
If it holds, the suspicious module's alert score becomes the fused score (logistic fitted on the whole validation set,
threshold set on normal tuning clips at the 10% budget, MEVA alerts must not exceed the current +1); otherwise nothing
changes. Writes outputs/results/person_scene_fusion.json.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from suspicious_persistence import ucf_series
from budget_sweep import threshold_for

BUDGET, REPEATS = 0.10, 20


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def recall_at_budget(score: np.ndarray, y: np.ndarray, budget: float = BUDGET) -> float:
    return float((score[y > 0] >= threshold_for(score[y == 0], budget)).mean())


def oof_fused(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y > 0):
        out[te] = LogisticRegression(C=1.0, class_weight="balanced").fit(x[tr], y[tr] > 0).decision_function(x[te])
    return out


def main() -> None:
    ucf, y = ucf_series("cache/person/ucf_person.npz", "weights/person_crime.pt")
    person = np.array([max((max(s) for s in v), default=0.0) for v in ucf])
    d = np.load("cache/person/ucf_person.npz")
    train_all = np.flatnonzero(d["split"] == "train")
    _, val = train_test_split(train_all, test_size=0.2, stratify=d["labels"][train_all], random_state=42)
    names = [str(d["paths"][i]) for i in val]
    table = {}
    for run in ("ucf-scene", "ucf-scene-normals"):
        zpath = Path("cache/kaggle_runs") / run / "out.zip"
        if zpath.is_file():
            with zipfile.ZipFile(zpath) as z, z.open("scene_scores.npz") as f:
                sc = np.load(f, allow_pickle=True)
                table.update(zip(map(str, sc["paths"]), sc["scores"]))
    keep = [i for i, n in enumerate(names) if n in table]
    if len(set(y[keep] > 0)) < 2:
        sys.exit('error: no normal validation videos have scene scores (run the ucf-scene-normals job).')
    person, y = person[keep], y[keep]
    scene = np.array([table[names[i]].max() for i in keep])
    x = np.stack([logit(person), logit(scene)], 1)
    fused = [oof_fused(x, y, s) for s in range(REPEATS)]
    res = {"data_source": "UCF-Crime validation videos (per-person scores, CATA segment scores)", "n": int(len(y)),
           "anomalous": int((y > 0).sum()), "budget": BUDGET, "videos_without_scene_score": len(names) - len(keep),
           "person": {"recall": recall_at_budget(person, y), "auc": float(roc_auc_score(y > 0, person))},
           "scene": {"recall": recall_at_budget(scene, y), "auc": float(roc_auc_score(y > 0, scene))},
           "fused": {"recall": float(np.mean([recall_at_budget(f, y) for f in fused])),
                     "auc": float(np.mean([roc_auc_score(y > 0, f) for f in fused]))}}
    best = max(res["person"]["recall"], res["scene"]["recall"])
    res["rule"] = {"recall_up_10pts": res["fused"]["recall"] >= best + 0.10,
                   "auc_not_below_either": res["fused"]["auc"] >= max(res["person"]["auc"], res["scene"]["auc"])}
    res["decision"] = "adopt (then threshold on tuning clips and MEVA check)" if all(res["rule"].values()) else "keep the person score alone"
    Path("outputs/results/person_scene_fusion.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

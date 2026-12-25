"""Judge the video fall models on datasets they did not train on (mission S4). Rule: docs/build/EXPERIMENTS.md S4-V.

    python scripts/mission_fall_eval.py --runs cache/kaggle_runs/m-fall-train2 --out outputs/mission/fall_video_lodo.json

A video's score is its highest window. The threshold used on a held-out dataset is the one that flags 10% of the normal
videos of the OTHER held-out datasets, so no dataset sets its own threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

FOLDS = {"le2i": ("le2i",), "mcfd": ("mcfd",), "small": ("urfd", "gmdcsa")}
BUDGET = 0.10


def videos(path: Path) -> dict[tuple[str, str], tuple[int, float]]:
    """(dataset, video) -> (is there a fall, highest window score)."""
    out: dict[tuple[str, str], tuple[int, float]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["dataset"], r["video"])
            label, score = out.get(key, (0, 0.0))
            out[key] = (max(label, int(r["label"])), max(score, float(r["score"])))
    return out


def combine(a: dict, b: dict) -> dict:
    """Mean of the two views' log-odds for every video."""
    def logit(p: float) -> float:
        p = min(max(p, 1e-6), 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    return {k: (a[k][0], float(1 / (1 + np.exp(-(logit(a[k][1]) + logit(b[k][1])) / 2)))) for k in a}


def threshold_at(normals: np.ndarray, budget: float = BUDGET) -> float:
    """Lowest threshold that flags at most `budget` of the normal scores."""
    s = np.sort(normals)[::-1]
    k = int(np.floor(budget * len(s)))
    return float(np.nextafter(s[k], 2.0))


def judge(per_fold: dict[str, dict]) -> dict:
    """Recall and false alarms of each held-out dataset at the threshold the other datasets give."""
    rows, meva = {}, {}
    for fold, names in FOLDS.items():
        if fold not in per_fold or not any(d in names for d, _ in per_fold[fold]):
            continue  # a dataset that never reached the windows job cannot be held out
        others = np.array([s for f, v in per_fold.items() if f != fold
                           for (d, _), (y, s) in v.items() if d in FOLDS[f] and y == 0])
        t = threshold_at(others)
        held = [v for (d, _), v in per_fold[fold].items() if d in names]
        y, s = np.array([h[0] for h in held]), np.array([h[1] for h in held])
        rows[fold] = {"videos": len(y), "falls": int(y.sum()), "threshold": t, "auc": float(roc_auc_score(y, s)),
                      "caught": float((s[y == 1] >= t).mean()), "false_alarms": float((s[y == 0] >= t).mean())}
        meva[fold] = sum(s >= t for (d, _), (_, s) in per_fold[fold].items() if d == "meva")
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("auc", "caught", "false_alarms")}
    return {"per_dataset": rows, "mean": mean, "meva_check_videos_flagged": {k: int(v) for k, v in meva.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    found = {p.stem: videos(p) for p in sorted(a.runs.rglob("*.csv"))}
    results: dict[str, dict] = {}
    for kind in ("lodo", "nosyn"):
        views = {v: {f: found[f"{kind}_{v}_{f}"] for f in FOLDS if f"{kind}_{v}_{f}" in found} for v in ("full", "crop")}
        both = {f: combine(views["full"][f], views["crop"][f]) for f in views["full"] if f in views["crop"]}
        for name, per_fold in (*views.items(), ("both", both)):
            if len(per_fold) >= 2:
                results[f"{kind}_{name}"] = judge(per_fold)
    out = {"data_source": "leave-one-dataset-out window scores of scripts/mission_fall_train.py (Le2i, MCFD, UR+GMDCSA)",
           "budget": BUDGET, "runs_found": sorted(found), "results": results}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v["mean"] | {"datasets": len(v["per_dataset"])} for k, v in results.items()}, indent=1))


if __name__ == "__main__":
    main()

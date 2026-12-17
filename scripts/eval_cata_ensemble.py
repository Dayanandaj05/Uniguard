"""One ensemble, fixed before scoring it: the current CATA model + the best-AUC seed of the `rwf` and `all` mixes.

Adopt only if RWF validation AUC rises by at least 0.01 over the current model, recall at the live
false-alarm budget beats it, and RWF validation false alarms stay at or below 10%.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cata_candidates import normal_windows
from preprocess_rwf import motion_energy
from src.models.cata import load_cata, score
from tune_alarms import persistent, threshold_at_budget

RUNS = Path("cache/kaggle_runs")
MEMBERS = {"current": "weights/cata_rwf.pt", "rwf-cata-1": "cache/kaggle_runs/cata2-a/out/rwf-cata-1.pt",
           "all-cata-1": "cache/kaggle_runs/cata2-b/out/all-cata-1.pt"}


def main() -> None:
    now = np.load(RUNS / "cata-thresholds/out/cata_val_scores.npz")
    y = now["labels"]
    val = [now["scores"]]
    for name, folder in (("rwf-cata-1", "cata2-a"), ("all-cata-1", "cata2-b")):
        d = np.load(RUNS / folder / "out" / f"{name}_scores.npz")
        assert (d["rwf_val_labels"] == y).all(), "validation order differs"
        val.append(d["rwf_val"])
    clips = normal_windows()
    models = [load_cata(w) for w in MEMBERS.values()]
    normal = np.array([persistent([float(np.mean([score(m, w, motion_energy(w))[0] for m in models]))
                                   for w in c]) for c in clips])
    mean = np.mean(val, axis=0)
    t = threshold_at_budget(normal, 0.0)
    result = {"data_source": "RWF-2000 validation split; threshold from normal distress tuning clips",
              "members": list(MEMBERS), "auc": float(roc_auc_score(y, mean)),
              "current_auc": float(roc_auc_score(y, val[0])), "threshold": t,
              "rwf_val_recall": float((mean[y == 1] >= t).mean()),
              "rwf_val_false_alarm_rate": float((mean[y == 0] >= t).mean())}
    before = json.loads(Path("outputs/results/alarm_tuning.json").read_text())["violence"]["after"]
    result["current_recall"] = before["rwf_val_recall"]
    result["adopt"] = bool(result["auc"] >= result["current_auc"] + 0.01
                           and result["rwf_val_recall"] > before["rwf_val_recall"]
                           and result["rwf_val_false_alarm_rate"] <= 0.10)
    Path("outputs/results/cata_ensemble.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

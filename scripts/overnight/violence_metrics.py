"""Metrics of the overnight violence models from their saved scores (no model is run, nothing is chosen here).

    python scripts/overnight/violence_metrics.py     # writes outputs/overnight/violence.json
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

RUNS = Path("cache/overnight/runs")


def metrics(y: np.ndarray, p: np.ndarray, t: float, groups: np.ndarray) -> dict:
    """Metrics at threshold t with a 95% interval of the accuracy, bootstrapped over source groups."""
    hit = p >= t
    tp, fn = int((hit & (y == 1)).sum()), int((~hit & (y == 1)).sum())
    fp, tn = int((hit & (y == 0)).sum()), int((~hit & (y == 0)).sum())
    rec, spec, pre = tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)
    by = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(2000):
        i = np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))])
        boot.append(float((hit[i] == y[i]).mean()))
    return {"n": len(y), "groups": len(by), "threshold": t, "accuracy": (tp + tn) / len(y),
            "accuracy_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "balanced_accuracy": (rec + spec) / 2, "recall": rec, "precision": pre,
            "f1": 2 * pre * rec / max(pre + rec, 1e-9), "false_alarm_rate": 1 - spec,
            "auc": float(roc_auc_score(y, p)), "confusion": [[tn, fp], [fn, tp]],
            "majority_baseline": float(max(y.mean(), 1 - y.mean()))}


def rows(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    group = lambda name: re.sub(r"_\d+$", "", Path(name).stem)
    reg = json.loads(Path("configs/prereg_violence.json").read_text())
    test = rows(RUNS / "vtest/out/rwf_test_scores.csv")
    y = np.array([int(r["label"]) for r in test])
    g = np.array([group(r["name"]) for r in test])
    result = {"data_source": "RWF-2000 official val folder (400 clips), one pre-registered read; RLVS cross-validation"}
    for key in ("primary", "ensemble"):
        result[f"rwf_test_{key}"] = metrics(y, np.array([float(r[key]) for r in test]), reg["threshold"], g)
    for name, run, threshold in (("rwf_out_of_fold", "vcv", reg["threshold"]), ("rlvs_out_of_fold", "rlvs", 0.5)):
        r = rows(RUNS / run / "out/oof.csv")
        result[name] = metrics(np.array([int(x["label"]) for x in r]), np.array([float(x["p"]) for x in r]),
                               threshold, np.array([x["group"] for x in r]))
    Path("outputs/overnight/violence.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

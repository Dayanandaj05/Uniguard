"""Set the live alert threshold of the per-person model the way it is used: any one person can alert.

The threshold is the level that at most 5% of NORMAL validation videos exceed with their highest
single person score. The test videos are then reported at that fixed level.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.person_crime import PersonCrime


def max_person_score(model: PersonCrime, feats: torch.Tensor, mask: torch.Tensor) -> float:
    """Highest P(not normal) over one video's person clips; 0 if nobody was found."""
    if not mask.any():
        return 0.0
    with torch.no_grad():
        return float(1 - torch.softmax(model(feats[mask].float()), -1)[:, 0].min())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--weights", default="weights/person_crime.pt")
    ap.add_argument("--out", default="outputs/results/e4_person_live_threshold.json")
    a = ap.parse_args()
    saved = torch.load(a.weights, map_location="cpu", weights_only=True)
    model = PersonCrime(len(saved["classes"]))
    model.load_state_dict(saved["state"])
    model.eval()
    d = np.load(a.features)
    y = d["labels"]
    feats = torch.from_numpy(d["feats"].reshape(len(y), -1, 16, 1280))
    mask = torch.from_numpy(d["mask"].reshape(len(y), -1))
    train_all = np.flatnonzero(d["split"] == "train")
    _, val = train_test_split(train_all, test_size=0.2, stratify=y[train_all], random_state=42)  # as in training
    test = np.flatnonzero(d["split"] == "test")
    scores = {name: np.array([max_person_score(model, feats[i], mask[i]) for i in ids])
              for name, ids in (("val", val), ("test", test))}
    threshold = float(np.quantile(scores["val"][y[val] == 0], 0.95))
    report = {"data_source": "UCF-Crime subset, per-person crops", "rule": "any person over threshold",
              "threshold": threshold, "note": "set on validation after the test list had already been scored once"}
    for name, ids in (("val", val), ("test", test)):
        hit = scores[name] >= threshold
        report[name] = {"videos": len(ids), "recall": float(hit[y[ids] > 0].mean()),
                        "false_alarm_rate": float(hit[y[ids] == 0].mean())}
    Path(a.out).write_text(json.dumps(report, indent=2))
    torch.save(saved | {"threshold": threshold}, a.weights)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

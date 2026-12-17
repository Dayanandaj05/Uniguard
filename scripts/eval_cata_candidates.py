"""The number that decides adoption: RWF validation recall at the LIVE false-alarm budget.

For each candidate, the Potential threshold is set so at most 5% of the normal distress tuning clips
reach it (the same rule as the live system), and recall is read from its RWF validation scores. A
candidate replaces the current model only if it beats the current model's recall (rule fixed before
the retraining results were seen).

Usage: eval_cata_candidates.py <kaggle run folder> [<folder> ...]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_rwf import motion_energy
from src.features.runtime import read_windows
from src.features.windows import window_bounds
from src.models.cata import load_cata, score
from tune_alarms import persistent, threshold_at_budget


def normal_windows() -> list[list[np.ndarray]]:
    """RGB windows of every NORMAL tuning clip."""
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        paths = [Path("cache/distress/clips") / r["clip"] for r in csv.DictReader(fh)
                 if r["split"] == "tuning" and r["label"] == "0"]
    clips = []
    for p in paths:
        c = json.loads(Path("cache/alarms/tuning", f"{p.stem}.json").read_text())
        clips.append(read_windows(p, window_bounds(c["num_frames"], c["fps"])))
    return clips


def main() -> None:
    clips = normal_windows()
    report: dict = {"data_source": "RWF-2000 validation split; threshold from normal distress tuning clips",
                    "candidates": {}}
    out = Path("outputs/results/cata_candidates.json")
    if out.is_file():
        report = json.loads(out.read_text())
    for folder in map(Path, sys.argv[1:]):
        for weights in sorted(folder.glob("*.pt")):
            model = load_cata(weights) if "-cata-" in weights.name else None
            if model is None:
                continue
            normal = np.array([persistent([score(model, w, motion_energy(w))[0] for w in c]) for c in clips])
            d = np.load(folder / f"{weights.stem}_scores.npz")
            t = threshold_at_budget(normal, 0.0)
            y = d["rwf_val_labels"]
            report["candidates"][weights.stem] = {
                "threshold": t, "rwf_val_recall": float((d["rwf_val"][y == 1] >= t).mean()),
                "rwf_val_false_alarm_rate": float((d["rwf_val"][y == 0] >= t).mean())}
            print(weights.stem, report["candidates"][weights.stem], flush=True)
            out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

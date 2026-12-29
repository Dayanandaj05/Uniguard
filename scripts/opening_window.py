"""Does validation support judging a shorter first window? Violence scores on the first 2, 3 and 5 s of the validation clips.

Uses the 256 validation clips carved from the RWF-2000 training split (never the official test clips).
The model's epoch was picked on these clips, so the levels are optimistic; the comparison between lengths is what counts.
Adoption rule, set before running: a length is used for opening decisions only if, at both live limits (potential and
critical), its false alarm rate on non-fight clips is no higher than the 5 s window's.

    python scripts/opening_window.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.live.models import LiveModels

CLIPS = ROOT / "cache/pack_val/rwf_val_clips"
LENGTHS = (2.0, 3.0, 5.0)
OUT = ROOT / "outputs/cycles/opening_window.json"


def read(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def main() -> None:
    models = LiveModels("configs/demo_final.yaml")
    rows = [r for r in csv.DictReader((ROOT / "cache/pack_val/rwf_split.csv").open()) if r["split"] == "val"]
    scores: dict[float, list[float]] = {s: [] for s in LENGTHS}
    labels = []
    for n, row in enumerate(rows, 1):
        frames, fps = read(CLIPS / row["path"])
        labels.append(int(row["label"]))
        for seconds in LENGTHS:
            scores[seconds].append(float(models.violence(frames[: round(seconds * fps)])[0]))
        if n % 32 == 0:
            print(f"{n}/{len(rows)}", flush=True)
    th = yaml.safe_load((ROOT / "configs/demo_final.yaml").read_text())["thresholds"]
    y = np.array(labels)
    result = []
    for seconds in LENGTHS:
        s = np.array(scores[seconds])
        row = {"seconds": seconds, "auc": float(roc_auc_score(y, s))}
        for name in ("violence_potential", "violence_critical"):
            row[name] = {"limit": th[name], "recall": float((s[y == 1] >= th[name]).mean()),
                         "false_alarm_rate": float((s[y == 0] >= th[name]).mean())}
        result.append(row)
        print(json.dumps(row))
    base = result[-1]
    for row in result[:-1]:
        row["adopted"] = all(row[k]["false_alarm_rate"] <= base[k]["false_alarm_rate"]
                             for k in ("violence_potential", "violence_critical"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"data_source": "RWF-2000 validation clips carved from train (256)", "clips": len(y),
                               "fights": int(y.sum()), "rows": result}, indent=1))


if __name__ == "__main__":
    main()

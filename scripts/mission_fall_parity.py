"""Does the app's video fall scorer agree with the judging job? GMDCSA24 subjects 1 and 4 (development clips).

    python scripts/mission_fall_parity.py --out outputs/mission/fall_parity.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mission_fall_verdict import key_of  # noqa: E402

from src.experts.fall_videomae import VideoFall  # noqa: E402
from src.features.windows import window_bounds  # noqa: E402

THRESHOLD = 0.8404227002109349


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    judged: dict[str, list[tuple[float, float]]] = {}
    with open("cache/kaggle_runs/m-fall-judge/out/windows.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] == "gmdcsa":
                judged.setdefault(r["video"], []).append((float(r["full"]), float(r["crop"])))
    model = VideoFall("weights/mission/fall_video/final_full", "weights/mission/fall_video/final_crop",
                      "mps" if torch.backends.mps.is_available() else "cpu")
    rows = []
    for f in sorted(Path("cache/distress_keypoints/heldout/falls").glob("*.json")):
        clip = json.loads(f.read_text())
        cap, frames = cv2.VideoCapture(f"cache/distress/clips/{clip['path']}"), []
        while (got := cap.read())[0]:
            frames.append(got[1])
        cap.release()
        scores = []
        for s, e in window_bounds(len(frames), float(clip["fps"])):
            boxes = [b for track in clip["boxes"] for b in track[s:e] if b is not None]
            scores.append(model(frames[s:e], np.array(boxes)))
        logit = lambda p: np.log(min(max(p, 1e-6), 1 - 1e-6) / (1 - min(max(p, 1e-6), 1 - 1e-6)))  # noqa: E731
        full, crop = (max(v[i] for v in judged[key_of(clip)[1]]) for i in (0, 1))
        rows.append({"clip": clip["path"], "label": clip["label"], "app": max(scores),
                     "job": float(1 / (1 + np.exp(-(logit(full) + logit(crop)) / 2)))})
    y = np.array([r["label"] for r in rows])
    out = {"data_source": "GMDCSA24 subjects 1 and 4 (development), app scorer against the Kaggle judging job",
           "clips": len(rows), "threshold": THRESHOLD}
    for who in ("app", "job"):
        s = np.array([r[who] for r in rows])
        out[who] = {"caught": float((s[y == 1] >= THRESHOLD).mean()), "false_alarms": float((s[y == 0] >= THRESHOLD).mean())}
    out["same_decision"] = float(np.mean([(r["app"] >= THRESHOLD) == (r["job"] >= THRESHOLD) for r in rows]))
    a.out.write_text(json.dumps(dict(out, rows=rows), indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

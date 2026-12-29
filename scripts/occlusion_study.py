"""Cycle 3 study: does hiding the people lower the violence score more than hiding other areas of the same size?

Validation fight clips carved from the RWF-2000 training split (never the official test clips). For each clip: the score,
then with each followed person hidden, then with the two whose hiding lowers it most both hidden, then with boxes of the
same sizes placed away from them (seed 42). One line per clip is appended, so the run can be stopped and started again.

    python scripts/occlusion_study.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.opening_window import CLIPS, read
from src.live.models import LiveModels
from src.live.tracklog import step_tracker
from src.xai.occlusion import Boxes, elsewhere, hide, join

OUT = ROOT / "outputs/cycles/occlusion"
MAX_PEOPLE = 6


def people_in(models: LiveModels, frames: list[np.ndarray]) -> dict[str, Boxes]:
    """Where each followed person is, frame by frame; the most present first."""
    tracker = models.new_tracker()
    found: dict[str, Boxes] = {}
    for n, frame in enumerate(frames):
        with models.gpu:
            people, confirmed = step_tracker(tracker, frame, models.detect(frame))
        h, w = frame.shape[:2]
        for tid, (box, _) in people.items():
            if tid in confirmed:
                x1, y1, x2, y2 = (int(v) for v in box)
                found.setdefault(tid, {})[n] = [(max(x1, 0), max(y1, 0), min(x2, w), min(y2, h))]
    return dict(sorted(found.items(), key=lambda kv: -len(kv[1]))[:MAX_PEOPLE])


def main() -> None:
    models = LiveModels("configs/demo_final.yaml")
    rows = [r for r in csv.DictReader((ROOT / "cache/pack_val/rwf_split.csv").open()) if r["split"] == "val" and r["label"] == "1"]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "val_fights_v2.jsonl"  # v1 put the random boxes on top of each other
    done = {json.loads(line)["clip"] for line in out.read_text().splitlines()} if out.is_file() else set()
    for n, row in enumerate(rows, 1):
        if row["path"] in done:
            continue
        frames, _ = read(CLIPS / row["path"])
        score = lambda areas: float(models.violence(hide(frames, areas))[0])  # noqa: E731
        people = people_in(models, frames)
        result = {"data_source": "RWF-2000 validation fight clips carved from train", "clip": row["path"],
                  "frames": len(frames), "score": score({}), "people": {t: score(a) for t, a in people.items()},
                  "frames_seen": {t: len(a) for t, a in people.items()}}
        if len(people) >= 2:
            pair = sorted(result["people"], key=result["people"].get)[:2]
            areas = join(people[pair[0]], people[pair[1]])
            result["pair"] = pair
            result["pair_score"] = score(areas)
            rng = np.random.default_rng(42)
            result["pair_random_scores"] = [score(elsewhere(areas, frames[0].shape[:2], rng)) for _ in range(3)]
        with out.open("a") as handle:
            handle.write(json.dumps(result) + "\n")
        print(f"{n}/{len(rows)} {row['path']} {result['score']:.3f} people {len(people)}", flush=True)


if __name__ == "__main__":
    main()

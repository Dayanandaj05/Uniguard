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

OUT = ROOT / "outputs/cycles/occlusion"
MAX_PEOPLE = 6

Boxes = dict[int, list[tuple[int, int, int, int]]]  # frame number -> areas to hide in it


def hide(frames: list[np.ndarray], areas: Boxes) -> list[np.ndarray]:
    """Copies of the frames with each area blurred beyond recognition."""
    out = []
    for n, frame in enumerate(frames):
        if n not in areas:
            out.append(frame)
            continue
        img = frame.copy()
        for x1, y1, x2, y2 in areas[n]:
            part = img[y1:y2, x1:x2]
            if part.size:
                small = cv2.resize(part, (3, 3), interpolation=cv2.INTER_AREA)
                img[y1:y2, x1:x2] = cv2.resize(small, (part.shape[1], part.shape[0]), interpolation=cv2.INTER_LINEAR)
        out.append(img)
    return out


def elsewhere(areas: Boxes, shape: tuple[int, int], rng: np.random.Generator) -> Boxes:
    """Boxes of the same sizes, moved (one shift per box position in the list) to where they overlap the originals least."""
    height, width = shape
    shifts = [(rng.random(), rng.random()) for _ in range(40)]

    def moved(shift: tuple[float, float], x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
        x, y = int(shift[0] * max(width - (x2 - x1), 0)), int(shift[1] * max(height - (y2 - y1), 0))
        return x, y, x + (x2 - x1), y + (y2 - y1)

    def covered(shift: tuple[float, float]) -> int:
        total = 0
        for boxes in areas.values():
            for a in (moved(shift, *b) for b in boxes):
                total += sum(max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) for b in boxes)
        return total

    best = min(shifts, key=covered)
    return {n: [moved(best, *b) for b in boxes] for n, boxes in areas.items()}


def join(*many: Boxes) -> Boxes:
    out: Boxes = {}
    for areas in many:
        for n, boxes in areas.items():
            out.setdefault(n, []).extend(boxes)
    return out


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
    out = OUT / "val_fights.jsonl"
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

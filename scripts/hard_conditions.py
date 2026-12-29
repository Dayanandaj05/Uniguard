"""Cycle 4: how much does the violence model lose on dark, heavily compressed and low-resolution pictures?

The 256 validation clips carved from the RWF-2000 training split (never the official test clips), each scored clean and
degraded, at the live limit of configs/demo_final.yaml.

Rule, set before running: a fix is tried only for a condition that loses more than 5 points of recall. The one fix
declared now is for dark pictures: when the mean brightness is below 60 of 255, a gamma curve lifts it to 100. It is
adopted only if it wins back at least half of the lost recall with no more false alarms than without it.

    python scripts/hard_conditions.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.opening_window import CLIPS, read
from src.live.models import LiveModels

OUT = ROOT / "outputs/cycles/hard_conditions"


def night(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    dark = 255 * (frame / 255.0) ** 2.2 * 0.5 + rng.normal(0, 4, frame.shape)
    return np.clip(dark, 0, 255).astype(np.uint8)


def compressed(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 12])[1], cv2.IMREAD_COLOR)


def low_resolution(frame: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (128, max(1, round(h * 128 / w))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def brighten(frames: list[np.ndarray]) -> list[np.ndarray]:
    mean = float(np.mean([f.mean() for f in frames]))
    if mean >= 60:
        return frames
    gamma = np.log(100 / 255) / np.log(max(mean, 1.0) / 255)
    table = (255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return [cv2.LUT(f, table) for f in frames]


CONDITIONS: dict[str, Callable | None] = {"clean": None, "night": night, "compressed": compressed, "low_resolution": low_resolution}


def main() -> None:
    models = LiveModels("configs/demo_final.yaml")
    limit = yaml.safe_load((ROOT / "configs/demo_final.yaml").read_text())["thresholds"]["violence_potential"]
    rows = [r for r in csv.DictReader((ROOT / "cache/pack_val/rwf_split.csv").open()) if r["split"] == "val"]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "scores.jsonl"
    done = {json.loads(line)["clip"] for line in out.read_text().splitlines()} if out.is_file() else set()
    for n, row in enumerate(rows, 1):
        if row["path"] in done:
            continue
        frames, _ = read(CLIPS / row["path"])
        rng = np.random.default_rng(42 + n)
        scores = {}
        for name, change in CONDITIONS.items():
            seen = frames if change is None else [change(f, rng) for f in frames]
            scores[name] = float(models.violence(seen)[0])
            if name == "night":
                scores["night_brightened"] = float(models.violence(brighten(seen))[0])
        with out.open("a") as handle:
            handle.write(json.dumps({"clip": row["path"], "label": int(row["label"]), "scores": scores}) + "\n")
        if n % 25 == 0:
            print(f"{n}/{len(rows)}", flush=True)
    got = [json.loads(line) for line in out.read_text().splitlines()]
    table = {name: {"recall": float(np.mean([r["scores"][name] >= limit for r in got if r["label"] == 1])),
                    "false_alarms": float(np.mean([r["scores"][name] >= limit for r in got if r["label"] == 0]))}
             for name in got[0]["scores"]}
    (OUT / "summary.json").write_text(json.dumps({"data_source": "256 RWF-2000 validation clips carved from train; "
                                                  "degradations made by scripts/hard_conditions.py",
                                                  "limit": limit, "clips": len(got), "conditions": table}, indent=1))
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()

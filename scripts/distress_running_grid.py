"""Choose the thresholds of `sudden running` on tuning data: UMN place 1 (two scenes) and MEVA tuning tracks. CPU.

    python scripts/distress_running_grid.py

The runs in UMN place 1 begin near 16.3 s and 43 s (read off the tuning video). Caught: a report within 4 s of the start.
Rule: no report elsewhere in place 1, at most 0.5 events an hour on MEVA, both runs caught; then the strictest speed.
Writes outputs/distress/running_grid.json.
"""
from __future__ import annotations

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distress_tune import MEVA, TUNE, load  # noqa: E402
from src.person.crowd import CrowdSettings, SuddenRunning  # noqa: E402

GRID = list(itertools.product((0.8, 1.0, 1.2, 1.5, 1.8), (3, 4), (0.4, 0.5, 0.6), (0.5, 1.0)))
STARTS = (16.3, 43.0)


def events(path: Path) -> list[list[float]]:
    """Start times of the separate reports, for every setting."""
    clip, out = load(path), []
    fps = float(clip["fps"])
    every = max(1, round(fps / 10))
    frames = [(i / fps, {str(n): (b[i], None) for n, b in enumerate(clip["boxes"]) if np.isfinite(b[i]).all()})
              for i in range(0, clip["boxes"].shape[1], every)]
    for fast, people, share, seconds in GRID:
        crowd, found, last = SuddenRunning(CrowdSettings(fast=fast, people=people, share=share, seconds=seconds)), [], -99.0
        for t, here in frames:
            if crowd.step(t, here) is not None:
                if t - last > 10.0:
                    found.append(round(t, 1))
                last = t
        out.append(found)
    return out


def main() -> None:
    place = TUNE / "umn/umn_place1.npz"
    files = [f for d in MEVA for f in sorted(d.glob("*.npz"))]
    with ProcessPoolExecutor(6) as pool:
        normal = list(pool.map(events, files))
        runs = events(place) if place.is_file() else [[] for _ in GRID]
    rows = []
    for g, (fast, people, share, seconds) in enumerate(GRID):
        caught = sum(any(s - 0.5 <= t <= s + 4.0 for t in runs[g]) for s in STARTS)
        rows.append({"fast": fast, "people": people, "share": share, "seconds": seconds, "caught_of_2": caught,
                     "false_in_place1": sum(not any(s - 0.5 <= t <= s + 8.0 for s in STARTS) for t in runs[g]),
                     "meva_per_hour": round(sum(len(r[g]) for r in normal) / 2.67, 2), "place1": runs[g]})
    good = lambda r: r["false_in_place1"] == 0 and r["meva_per_hour"] <= 0.5
    rows.sort(key=lambda r: (-good(r), -r["caught_of_2"], -r["fast"], -r["share"], -r["seconds"]))
    (ROOT / "outputs/distress/running_grid.json").write_text(json.dumps(
        {"data_source": "UMN place 1; MEVA tuning tracks", "place1_available": place.is_file(), "settings": rows}, indent=1))
    print("place 1 ready:", place.is_file())
    for r in rows[:8]:
        print(r)


if __name__ == "__main__":
    main()

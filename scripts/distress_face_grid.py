"""How close a hand must be to count as `at the face` (EXPERIMENTS.md D5, rule there). Tuning and simulated data, CPU.

    python scripts/distress_face_grid.py         # writes outputs/distress/face_grid.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distress_tune import MEVA, TUNE, load  # noqa: E402
from src.person.signs import Settings, follow  # noqa: E402

LIMITS = (0.8, 1.0, 1.2, 1.4)


def events(path: Path) -> list[int]:
    """Separate protective events per limit."""
    clip, out = load(path), []
    if "meva" in str(path):
        clip = dict(clip, motion=np.zeros(clip["boxes"].shape[:2], np.float32))
    for face in LIMITS:
        last, n = {}, 0

        def look(monitor, t):
            nonlocal n
            for r in monitor.report():
                if "protective" in r["signs"]:
                    n += t - last.get(r["number"], -99.0) > 30.0
                    last[r["number"]] = t

        follow(clip, replace(Settings(), face=face), look, max(1, round(float(clip["fps"]) / 10)))
        out.append(n)
    return out


def main() -> None:
    sim = sorted((ROOT / "cache/distress_sprint/simulated").glob("*.npz"))
    real = sorted((TUNE / "mcad").glob("*.npz")) + sorted((TUNE / "kth").glob("*.npz"))
    meva = [f for d in MEVA for f in sorted(d.glob("*.npz"))]
    with ProcessPoolExecutor(6) as pool:
        s, r, m = (np.array(list(pool.map(events, v, chunksize=c))) for v, c in ((sim, 1), (real, 16), (meva, 1)))
    face = np.array([f.stem.startswith("face") for f in sim])
    rows = [{"face": x, "simulated_caught_of_10": int((s[face, i] > 0).sum()), "simulated_false_of_30": int((s[~face, i] > 0).sum()),
             "real_false_clips": float((r[:, i] > 0).mean()), "meva_per_hour": float(m[:, i].sum() / 2.67)} for i, x in enumerate(LIMITS)]
    (ROOT / "outputs/distress/face_grid.json").write_text(json.dumps(
        {"data_source": "SIMULATED (Blender) for catches; MCAD and KTH tuning people and MEVA tuning tracks for false alarms",
         "limits": rows}, indent=1))
    print(*rows, sep="\n")


if __name__ == "__main__":
    main()

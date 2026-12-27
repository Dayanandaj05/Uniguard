"""`Calling for help` as the app runs it (all its forms together) for the best settings of help_grid.json. Tuning data, CPU.

Same rule as scripts/distress_help_grid.py, applied to the whole sign. Writes outputs/distress/help_whole.json.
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

KEYS = ("raised", "swing", "turns", "sure", "clear")
TOP = json.loads((ROOT / "outputs/distress/help_grid.json").read_text())["settings"][:4]


def events(path: Path) -> list[int]:
    clip, out = load(path), []
    if not len(clip["motion"]) or "meva" in str(path):
        clip = dict(clip, motion=np.zeros(clip["boxes"].shape[:2], np.float32))
    for s in TOP:
        cfg, last, n = replace(Settings(), **{k: s[k] for k in KEYS}), {}, 0

        def look(monitor, t):
            nonlocal n
            for r in monitor.report():
                if "help" in r["signs"]:
                    n += t - last.get(r["number"], -99.0) > 30.0
                    last[r["number"]] = t

        follow(clip, cfg, look, max(1, round(float(clip["fps"]) / 10)))
        out.append(n)
    return out


def main() -> None:
    clips = sorted((TUNE / "mcad").glob("*.npz")) + sorted((TUNE / "kth").glob("*.npz"))
    meva = [f for d in MEVA for f in sorted(d.glob("*.npz"))]
    with ProcessPoolExecutor(6) as pool:
        got, normal = np.array(list(pool.map(events, clips, chunksize=16))) > 0, np.array(list(pool.map(events, meva)))
    kth, wave = np.array([f.parent.name == "kth" for f in clips]), np.array(["_A02_" in f.stem or "handwaving" in f.stem for f in clips])
    rows = [{k: s[k] for k in KEYS} | {"caught_mcad": got[wave & ~kth, i].mean(), "caught_kth": got[wave & kth, i].mean(),
                                      "false_mcad": got[~wave & ~kth, i].mean(), "false_kth": got[~wave & kth, i].mean(),
                                      "meva_per_hour": normal[:, i].sum() / 2.67} for i, s in enumerate(TOP)]
    (ROOT / "outputs/distress/help_whole.json").write_text(json.dumps(
        {"data_source": "MCAD and KTH tuning people; MEVA tuning tracks", "settings": rows}, indent=1, default=float))
    for r in rows:
        print({k: round(float(v), 3) for k, v in r.items()})


if __name__ == "__main__":
    main()

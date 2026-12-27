"""Choose how many and how large arm swings count as signalling for help. Tuning data only, CPU.

    python scripts/distress_lifts_grid.py

Same rule as scripts/distress_help_grid.py: at most 5% of the non-waving clips of MCAD and of KTH and at most one event an
hour on MEVA; then most KTH waving clips caught; then the fewest false events. Writes outputs/distress/lifts_grid.json.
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
from distress_help_grid import facts  # noqa: E402
from distress_tune import MEVA, TUNE  # noqa: E402
from src.person.signs import Lifts, Settings  # noqa: E402

GRID = list(itertools.product((0.5, 0.7, 0.9, 1.1), (-0.15, 0.0, 0.15), (3, 4, 5, 6)))
HOLD = 2.0


def judge(path: Path) -> list[int]:
    """Events of HOLD seconds or more, for every setting."""
    people, out = facts(path), []
    for lift, peak, lifts in GRID:
        cfg, n = Settings(lift=lift, peak=peak, lifts=lifts), 0
        for rows in people:
            arms, last = (Lifts(), Lifts()), -9.0
            for t, places, _, lying in rows:
                if max([a.update(t, p, not lying, cfg) for a, p in zip(arms, places)]) >= HOLD:
                    n += t - last > 3.0
                    last = t
        out.append(n)
    return out


def main() -> None:
    clips = sorted((TUNE / "mcad").glob("*.npz")) + sorted((TUNE / "kth").glob("*.npz"))
    meva = [f for d in MEVA for f in sorted(d.glob("*.npz"))]
    with ProcessPoolExecutor(6) as pool:
        got, normal = np.array(list(pool.map(judge, clips, chunksize=8))), np.array(list(pool.map(judge, meva)))
    kth, wave = np.array([f.parent.name == "kth" for f in clips]), np.array(["_A02_" in f.stem or "handwaving" in f.stem for f in clips])
    rows = []
    for g, (lift, peak, lifts) in enumerate(GRID):
        hit = got[:, g] > 0
        rows.append({"lift": lift, "peak": peak, "lifts": lifts, "caught_kth": float(hit[kth & wave].mean()),
                     "caught_mcad": float(hit[~kth & wave].mean()), "false_kth": float(hit[kth & ~wave].mean()),
                     "false_mcad": float(hit[~kth & ~wave].mean()), "meva_per_hour": float(normal[:, g].sum() / 2.67)})
    good = lambda r: r["false_kth"] <= 0.05 and r["false_mcad"] <= 0.05 and r["meva_per_hour"] <= 1.0
    rows.sort(key=lambda r: (-good(r), -r["caught_kth"], r["meva_per_hour"], r["false_kth"] + r["false_mcad"], -r["lifts"]))
    (ROOT / "outputs/distress/lifts_grid.json").write_text(json.dumps(
        {"data_source": "MCAD and KTH tuning people; MEVA tuning tracks", "kth_waving": int((kth & wave).sum()), "settings": rows}, indent=1))
    print(int((kth & wave).sum()), "KTH waving clips")
    for r in rows[:10]:
        print({k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    main()

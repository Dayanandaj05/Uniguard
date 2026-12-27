"""Choose the thresholds of `calling for help` on tuning data (MCAD tuning people, MEVA tuning tracks). CPU, about a minute.

    python scripts/distress_help_grid.py

Rule: among settings with at most 5% of the non-waving clips and at most 1 event an hour on MEVA (2 s hold), the one that
catches most waving clips. Writes outputs/distress/help_grid.json.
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
from src.person.signs import Hand, Settings, Timer, frame_facts, hand_up  # noqa: E402

GRID = list(itertools.product((0.0, 0.15), (0.05, 0.1), (0.5, 1.0, 1.5), (0.3, 0.5, 0.7), (0.0, 0.3)))
HOLDS = (1.5, 2.0)


def facts(path: Path) -> list[tuple[list, float]]:
    """Per person: (time, hands, both hands above the nose, lying) at about 10 frames a second."""
    clip, out = load(path), []
    fps = float(clip["fps"])
    every = max(1, round(fps / 10))
    for k, b in zip(clip["tracks"], clip["boxes"]):
        rows = []
        for i in range(0, len(b), every):
            if np.isfinite(b[i]).all():
                f = frame_facts(k[i], b[i], Settings())
                rows.append((i / fps, f["hands"], f["both_up"], bool(f["lying"])))
        out.append(rows)
    return out


def judge(path: Path) -> list[list[float]]:
    """For every setting, the length of each event of any person in the file."""
    people, result = facts(path), []
    for raised, swing, turns, sure, clear in GRID:
        cfg = Settings(raised=raised, swing=swing, turns=turns, sure=sure, clear=clear)
        events = []
        for rows in people:
            hands, both, peak, last = (Hand(), Hand()), Timer(1.0), 0.0, -9.0
            for t, places, both_up, lying in rows:
                now = both.update(t, both_up)
                for hand, place in zip(hands, places):
                    seconds, moving = hand.update(t, place, None if place is None else False if lying else hand_up(place, cfg), cfg)
                    now = max(now, seconds if moving else 0.0)
                if now:
                    peak, last = max(peak, now), t
                elif peak and t - last > 1.0:
                    events.append(peak)
                    peak = 0.0
            events.append(peak)
        result.append([round(e, 2) for e in events if e >= min(HOLDS)])
    return result


def main() -> None:
    clips = sorted((TUNE / "mcad").glob("*.npz"))
    meva = [f for d in MEVA for f in sorted(d.glob("*.npz"))]
    hours = sum(np.load(f)["tracks"].shape[1] / float(np.load(f)["fps"]) for f in meva) / 3600
    with ProcessPoolExecutor(6) as pool:
        got, normal = list(pool.map(judge, clips, chunksize=8)), list(pool.map(judge, meva))
    wave = np.array(["_A02_" in f.stem for f in clips])
    rows = []
    for g, setting in enumerate(GRID):
        for hold in HOLDS:
            fired = np.array([any(e >= hold for e in r[g]) for r in got])
            rows.append({"raised": setting[0], "swing": setting[1], "turns": setting[2], "sure": setting[3], "clear": setting[4],
                         "hold_s": hold,
                         "caught": float(fired[wave].mean()), "false_clips": float(fired[~wave].mean()),
                         "meva_per_hour": sum(e >= hold for r in normal for e in r[g]) / hours})
    rows.sort(key=lambda r: (-(r["false_clips"] <= 0.05 and r["meva_per_hour"] <= 1.0), -r["caught"], r["false_clips"]))
    (ROOT / "outputs/distress").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/distress/help_grid.json").write_text(json.dumps(
        {"data_source": "MCAD tuning people and cameras; MEVA train and dev2 (tuning)", "waving_clips": int(wave.sum()),
         "other_clips": int((~wave).sum()), "meva_hours": hours, "settings": rows}, indent=1))
    print(int(wave.sum()), "waving,", int((~wave).sum()), "other clips")
    for r in rows[:8] + sorted(rows, key=lambda r: -r["caught"])[:6]:
        print({k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    main()

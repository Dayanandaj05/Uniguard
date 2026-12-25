"""95% Wilson intervals for the night's development figures that were saved without one.

    python scripts/night_intervals.py --out outputs/experiments/2026-12-25_intervals.json
"""
from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "outputs/experiments"


def wilson(rate: float, n: int) -> list[float]:
    z = 1.96
    mid, half = rate + z * z / (2 * n), z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    return [round(max(0.0, (mid - half) / (1 + z * z / n)), 3), round(min(1.0, (mid + half) / (1 + z * z / n)), 3)]


def figure(recall: float, fa: float, positive: int, negative: int) -> dict:
    return {"recall": recall, "recall_ci95": wilson(recall, positive), "false_alarm_rate": fa,
            "false_alarm_rate_ci95": wilson(fa, negative), "positive": positive, "negative": negative,
            "accuracy": (recall * positive + (1 - fa) * negative) / (positive + negative)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    falls = json.loads((EXP / "2026-12-24_fall_windows/summary.json").read_text())
    scene = json.loads((EXP / "2026-12-24_scene_live/s2.json").read_text())
    out = {"data_source": "fall_windows/summary.json and scene_live/s2.json; clips treated as independent"}
    for name, key in (("falls_cauca_live", "live"), ("falls_cauca_new", "new")):
        r = falls[key]
        out[name] = figure(r["cauca_recall"], r["cauca_false_alarm_rate"], r["cauca_falls"], r["cauca_normals"])
    for name, key in (("suspicious_person", "person"), ("suspicious_scene", "scene")):
        r = scene[key]["0.025"]
        out[name] = figure(r["recall"], r["false_alarm_rate"], scene["videos"]["suspicious"], scene["videos"]["normal"])
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()

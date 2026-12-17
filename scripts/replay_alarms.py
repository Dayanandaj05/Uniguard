"""Run the real alert code on cached tracks and scores, to compare settings without the models.

Usage: replay_alarms.py before|after  (writes outputs/results/alarm_replay_<name>.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import alert_config
from src.app.pipeline import analyse
from src.experts.distress import HOLD_SECONDS


class Cached:
    """Stands in for SuspiciousExpert with the saved per-window scores."""

    def __init__(self, people: list[dict], threshold: float, fps: float, num_frames: int) -> None:
        from src.features.windows import window_bounds

        self.threshold = threshold
        self.by_window = dict(zip(window_bounds(num_frames, fps), people))

    def __call__(self, start: int, end: int) -> dict:
        return {t: {"class": c, "p": p} for t, (c, p) in self.by_window[(start, end)].items()}


def main(name: str) -> None:
    if name == "before":  # the posture rules as they were: every cue, one second
        HOLD_SECONDS.update(dict.fromkeys(HOLD_SECONDS, 1.0))
    fall = joblib.load("cache/fall/fall_classifier.joblib")
    threshold = float(torch.load("weights/person_crime.pt", map_location="cpu", weights_only=True)["threshold"])
    cfg = alert_config()
    report: dict = {"data_source": "cached scores: distress tuning clips; MEVA normal footage (not hand-checked)"}
    for which in ("tuning", "meva"):
        rows = []
        for f in sorted(Path("cache/alarms", which).glob("*.json")):
            c = json.loads(f.read_text())
            res = analyse(c, violence=lambda i, c=c: (c["cata"][i], None), alert_cfg=cfg, fall_model=fall,
                          suspicious=Cached(c["people"], threshold, c["fps"], c["num_frames"]))
            rows.append((c["label"], [a["module"] for a in res["alerts"]], c["num_frames"] / c["fps"]))
        if not rows:
            continue
        modules = ("Distress", "Violence", "Suspicious activity")
        out = {}
        for label, kind in ((0, "normal"), (1, "fall")):
            group = [r for r in rows if r[0] == label]
            if not group:
                continue
            hours = sum(r[2] for r in group) / 3600
            out[kind] = {"clips": len(group), "hours": hours,
                         "clips_with_alert": float(np.mean([bool(r[1]) for r in group])),
                         "alerts": sum(len(r[1]) for r in group),
                         "alerts_per_hour": sum(len(r[1]) for r in group) / hours,
                         "alerts_by_module": {m: sum(r[1].count(m) for r in group) for m in modules},
                         "clips_by_module": {m: sum(m in r[1] for r in group) for m in modules}}
        report[which] = out
    Path(f"outputs/results/alarm_replay_{name}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])

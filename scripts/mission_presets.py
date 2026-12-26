"""Quiet / Balanced / Sensitive thresholds for the default models, with what each costs. Writes configs/presets_live.json.

    python scripts/mission_presets.py

Balanced is the model config as shipped. Violence: thresholds at 2% and 15% false alarms of the out-of-fold non-fight
scores. Falls: the live classifier on CAUCAFall, in 5 s windows as the app runs it. Suspicious: rows of outputs/results/alarm_budget_sweep.json.
All are development sets: the figures describe the trade-off and are not test results.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for  # noqa: E402
from fall_more_data import CAUCA, load  # noqa: E402

from src.features.windows import window_bounds  # noqa: E402
from src.person.fall_classifier import load_fall_model, video_fall_score  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

CONFIG = Path("configs/demo_mission.yaml")


def rate(y: np.ndarray, s: np.ndarray, t: float) -> dict[str, float]:
    return {"caught": float((s[y == 1] >= t).mean()), "false_alarms": float((s[y == 0] >= t).mean())}


def main() -> None:
    pinned = yaml.safe_load(CONFIG.read_text())
    live = pinned["thresholds"]
    with open("weights/mission/violence/oof.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    vy, vs = np.array([int(float(r["label"])) for r in rows]), np.array([float(r["p"]) for r in rows])
    sweep = {r["budget"]: r["suspicious"] for r in
             json.loads(Path("outputs/results/alarm_budget_sweep.json").read_text())["rows"]}
    model, cfg = load_fall_model(pinned["weights"]["fall"])["model"], load_pose_rules_config()
    clips = load([CAUCA])
    fy, fs = np.array([c["label"] for c in clips]), np.array([
        video_fall_score(c, window_bounds(len(c["tracks"][0]) if c["tracks"] else 0, float(c["fps"])), cfg,
                         {"model": model, "threshold": 0.0}) if c["tracks"] else 0.0 for c in clips])

    values = {"quiet": {"violence_potential": threshold_for(vs[vy == 0], 0.02), "fall": 0.80,
                        "suspicious": sweep[0.05]["threshold"]},
              "balanced": {k: live[k] for k in ("violence_potential", "fall", "suspicious")},
              "sensitive": {"violence_potential": threshold_for(vs[vy == 0], 0.15), "fall": 0.50,
                            "suspicious": sweep[0.2]["threshold"]}}
    presets = {}
    for name, th in values.items():
        budget = {"quiet": 0.05, "balanced": 0.1, "sensitive": 0.2}[name]
        presets[name] = {"thresholds": th, "measured": {
            "violence": rate(vy, vs, th["violence_potential"]), "fall": rate(fy, fs, th["fall"]),
            "suspicious": {"caught": sweep[budget]["recall"], "false_alarms": sweep[budget]["false_alarm_rate"]}}}
    out = {"data_source": "violence: out-of-fold, RWF-2000 training folder (1600); falls: CAUCAFall in 5 s windows (100); "
                          "suspicious: UCF-Crime validation (111). Development sets.",
           "model_config": str(CONFIG), "presets": presets}
    Path("configs/presets_live.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(presets, indent=1))


if __name__ == "__main__":
    main()

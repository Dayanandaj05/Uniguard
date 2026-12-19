"""Replay cached tracks through `analyse` with the live forest and the forest + CNN ensemble (10% setting).

Gate fixed before running: the ensemble goes live only if, on MEVA normal footage (0.67 h, not tuned on),
its fall (Distress) alerts are at most the live forest's plus 1, and on the normal tuning clips the share of clips
with a fall alert is at most 15%. Falls caught on the tuning fall clips are reported, not gated. Changes no live setting.
Writes outputs/results/fall_sequence_replay.json.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_alarms import Cached
from run_pipeline import alert_config
from src.app.pipeline import analyse


def main() -> None:
    row = next(r for r in json.loads(Path("outputs/results/alarm_budget_sweep.json").read_text())["rows"] if abs(r["budget"] - 0.10) < 1e-9)
    t1 = row["violence"]["threshold"]
    cfg = replace(alert_config(), t1_potential=t1, release_threshold=t1 * 2 / 3)
    models = {"live_forest": joblib.load("cache/fall/fall_classifier.joblib"),
              "forest_plus_cnn": joblib.load("cache/fall/fall_classifier_seq.joblib")}
    models["live_forest"] = dict(models["live_forest"], threshold=row["fall"]["threshold"])
    out: dict = {"data_source": "cached tracks: distress tuning clips (tuned on) and MEVA normal footage (not tuned on, not hand-checked)"}
    for name, fall in models.items():
        res = {}
        for which in ("tuning", "meva"):
            rows = []
            for f in sorted(Path("cache/alarms", which).glob("*.json")):
                c = json.loads(f.read_text())
                r = analyse(c, violence=lambda i, c=c: (c["cata"][i], None), alert_cfg=cfg, fall_model=fall,
                            suspicious=Cached(c["people"], row["suspicious"]["threshold"], c["fps"], c["num_frames"]))
                rows.append((c["label"], sum(a["module"] == "Distress" for a in r["alerts"]), c["num_frames"] / c["fps"]))
            for label, kind in ((0, "normal"), (1, "fall")):
                g = [x for x in rows if x[0] == label]
                if g:
                    res[f"{which}_{kind}"] = {"clips": len(g), "hours": sum(x[2] for x in g) / 3600,
                                              "clips_with_distress_alert": float(np.mean([x[1] > 0 for x in g])),
                                              "distress_alerts": int(sum(x[1] for x in g))}
        out[name] = res
    a, b = out["live_forest"], out["forest_plus_cnn"]
    out["gate"] = {"meva_alerts_at_most_live_plus_1": b["meva_normal"]["distress_alerts"] <= a["meva_normal"]["distress_alerts"] + 1,
                   "tuning_normal_clips_with_alert_at_most_15pct": b["tuning_normal"]["clips_with_distress_alert"] <= 0.15}
    out["decision"] = "go live" if all(out["gate"].values()) else "keep the live forest"
    Path("outputs/results/fall_sequence_replay.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

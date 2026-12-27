"""Screen figures for the default model set with the video fall model (`demo-final`). Reads result files; types no number.

    python scripts/fall_switch_results.py  ->  configs/demo_results_final.json, configs/presets_final.json

Falls: CAUCAFall in 5 s windows, as live mode judges them: the two views are combined window by window (80% caught). The
verdict of rule S4-V (outputs/mission/fall_verdict.json) took each view's best window first, which gave 82%: one clip more. A development set: the rule S4-V was judged on it. Everything else is copied from the files of `demo-mission`.
The Quiet (0.95) and Sensitive (0.50) fall thresholds are plain round choices, not tuned; only their cost is measured.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from night_results import row  # noqa: E402

WINDOWS = ROOT / "cache/kaggle_runs/m-fall-judge/out/windows.csv"


def cauca_scores() -> tuple[np.ndarray, np.ndarray]:
    """(is a fall, highest window score) per CAUCAFall clip."""
    def logit(p: float) -> float:
        p = min(max(p, 1e-6), 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    best: dict[str, float] = {}
    with WINDOWS.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] == "cauca":
                p = 1 / (1 + np.exp(-(logit(float(r["full"])) + logit(float(r["crop"]))) / 2))
                best[r["video"]] = max(best.get(r["video"], 0.0), p)
    return np.array(["fall" in v.split("/")[-2].lower() for v in best]), np.array(list(best.values()))


def main() -> None:
    th = yaml.safe_load((ROOT / "configs/demo_final.yaml").read_text())["thresholds"]
    verdict = json.loads((ROOT / "outputs/mission/fall_verdict.json").read_text())
    got = verdict["per_dataset"]["cauca"]["video_model"]
    y, s = cauca_scores()
    cost = lambda t: {"caught": float((s[y] >= t).mean()), "false_alarms": float((s[~y] >= t).mean())}  # noqa: E731
    now = cost(th["fall_video"])
    if (len(y), int(y.sum())) != (got["videos"], got["falls"]) or now["caught"] > got["caught"]:
        sys.exit(f"window scores and verdict disagree: {now} against {got}")

    old = json.loads((ROOT / "configs/demo_results_mission.json").read_text())
    falls = row("Falls", "Video model: two fine-tuned VideoMAE-Base (in this demo)", "CAUCAFall", got["falls"],
                got["videos"] - got["falls"], now["caught"], now["false_alarms"],
                "judged in 5-second windows, as the camera view does; a development set, trained on other datasets")
    rows = [r if r["category"] != "Falls" else dict(r, model=r["model"].replace(" (in this demo)", " (the earlier default)"))
            for r in old["rows"]]
    rows.insert(1, falls)
    out = {k: v for k, v in old.items() if k != "fall_training_loso"}
    (ROOT / "configs/demo_results_final.json").write_text(json.dumps(dict(
        out, data_source="cache/kaggle_runs/m-fall-judge/out/windows.csv (falls, video model); configs/demo_results_mission.json (rest)",
        rows=rows), indent=1))

    presets = json.loads((ROOT / "configs/presets_live.json").read_text())
    for name, t in (("quiet", 0.95), ("balanced", th["fall_video"]), ("sensitive", 0.50)):
        p = presets["presets"][name]
        p["thresholds"].pop("fall")
        p["thresholds"]["fall_video"], p["measured"]["fall"] = t, cost(t)
    presets.update(model_config="configs/demo_final.yaml", data_source=presets["data_source"].replace(
        "falls: CAUCAFall in 5 s windows (100)", "falls: video model on CAUCAFall in 5 s windows (100)"))
    (ROOT / "configs/presets_final.json").write_text(json.dumps(presets, indent=1))
    print(json.dumps(falls, indent=1), json.dumps({k: v["measured"]["fall"] for k, v in presets["presets"].items()}))


if __name__ == "__main__":
    main()

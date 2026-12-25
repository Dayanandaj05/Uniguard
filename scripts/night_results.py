"""Performance-screen rows for the two optional model sets, built from the experiment files.

    python scripts/night_results.py   ->  configs/demo_results_falls.json, configs/demo_results_scene.json
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FALLS = ROOT / "outputs/experiments/2026-12-24_fall_windows/summary.json"
SCENE = ROOT / "outputs/experiments/2026-12-24_scene_live/s2.json"


def row(category: str, model: str, dataset: str, positive: int, negative: int, recall: float, fa: float,
        protocol: str) -> dict:
    tp, fp = recall * positive, fa * negative
    precision = tp / (tp + fp) if tp + fp else 0.0
    return {"category": category, "model": model, "dataset": dataset, "n": positive + negative, "protocol": protocol,
            "accuracy": (tp + negative - fp) / (positive + negative), "balanced_accuracy": (recall + 1 - fa) / 2,
            "recall": recall, "precision": precision,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "false_alarm_rate": fa, "majority_baseline": max(positive, negative) / (positive + negative)}


def main() -> None:
    base = json.loads((ROOT / "configs/demo_results_new.json").read_text())
    falls = json.loads(FALLS.read_text())["new"]
    scene = json.loads(SCENE.read_text())
    s = scene["scene"]["0.025"]
    for name, category, new in (
            ("falls", "Falls", row("Falls", "Temporal network on pose (optional)", "CAUCAFall", falls["cauca_falls"],
                                   falls["cauca_normals"], falls["cauca_recall"], falls["cauca_false_alarm_rate"],
                                   "5 s windows as in live mode; development data, looked at more than once")),
            ("scene", "Suspicious activity",
             row("Suspicious activity", "Scene model, whole view (optional)", "UCF-Crime subset",
                 scene["videos"]["suspicious"], scene["videos"]["normal"], s["recall"], s["false_alarm_rate"],
                 "training videos, out-of-fold, 5 s windows; threshold set on these videos"))):
        rows = [r for r in base["rows"] if not (r["category"] == category and "in this demo" in r["model"].lower())
                and not (category == "Suspicious activity" and r["model"].startswith("Per-person"))] + [new]
        out = dict(base, data_source=f"{FALLS if name == 'falls' else SCENE} and demo_results_new.json".replace(
            str(ROOT) + "/", ""), rows=rows)
        (ROOT / f"configs/demo_results_{name}.json").write_text(json.dumps(out, indent=1))
        print(name, json.dumps(new))


if __name__ == "__main__":
    main()

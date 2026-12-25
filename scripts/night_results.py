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


LOCKED = ROOT / "outputs/experiments/2026-12-25_locked"


def unseen() -> list[dict]:
    """The locked sets, scored once, for the default models. `threshold_key` lets the screen hide a row if it changes."""
    v = json.loads((LOCKED / "violence.json").read_text())["models"]["VideoMAE (demo-new)"]["potential"]
    f = json.loads((LOCKED / "falls_oops.json").read_text())["models"]["live"]
    s = json.loads((LOCKED / "shop.json").read_text())["models"]["per-person (live)"]
    return [{"category": c, "set": name, "clips": r["clips"], "recall": r["recall"],
             "false_alarm_rate": r["false_alarm_rate"], "threshold_key": key, "threshold": r["threshold"]}
            for c, name, key, r in (
                ("Violence", "CCTV fight clips from another source", "violence_potential", v),
                ("Falls", "real accidents filmed by hand (OOPS-Fall)", "fall", f),
                ("Suspicious activity", "staged shoplifting in another shop", "suspicious", s))]


def main() -> None:
    (ROOT / "configs/unseen_results_night.json").write_text(json.dumps(
        {"data_source": "outputs/experiments/2026-12-25_locked/{violence,falls_oops,shop}.json", "rows": unseen()},
        indent=1))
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

"""Alert thresholds of the overnight VideoMAE model. Rule fixed in the commit made before any of these scores.

    python scripts/overnight/calibrate_videomae.py     # writes outputs/overnight/calibration.json, configs/demo_new.yaml

potential = the higher of the cross-validation threshold and the lowest threshold at which at most 10% of the normal
            distress TUNING clips have a window at or above it (the budget of the current demo).
critical  = the higher of potential and the lowest threshold exceeded by at most 1% of the out-of-fold RWF non-fights.
MEVA normal footage only measures the cost; nothing is chosen on it. No test set is opened.
The out-of-fold scores come from the fold models, the other scores from the final model trained on all 1600 clips.
    --weights / --oof / --out / --config point the same rule at a retrained model (mission S3-V).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.experts.violence_videomae import videomae_violence  # noqa: E402

WEIGHTS = Path("weights/overnight/violence")
OUT = Path("outputs/overnight/calibration.json")
DEVICE = "cpu"


def budget(scores: np.ndarray, rate: float) -> float:
    """Lowest threshold with at most `rate` of the scores at or above it."""
    allowed = int(rate * len(scores))
    return float(np.nextafter(np.sort(scores)[::-1][allowed], 1.0))


def window_scores(video: Path) -> tuple[list[float], list[float]]:
    """Score and seconds of every window of one video."""
    scorer = videomae_violence(video, WEIGHTS, DEVICE)
    scores, seconds = [], []
    for i in range(len(scorer.bounds)):
        t0 = time.time()
        scores.append(scorer(i)[0])
        seconds.append(time.time() - t0)
    return scores, seconds


def main() -> None:
    global WEIGHTS, OUT, DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(WEIGHTS), type=Path)
    ap.add_argument("--oof", default="cache/overnight/runs/vcv/out/oof.csv")
    ap.add_argument("--out", default=str(OUT), type=Path)
    ap.add_argument("--config", default="configs/demo_new.yaml", help="pinned model file to write")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    WEIGHTS, OUT, DEVICE = a.weights, a.out, a.device
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        normals = [r["clip"] for r in csv.DictReader(fh) if r["split"] == "tuning" and r["label"] == "0"]
    with open(a.oof, newline="") as fh:
        nonfight = np.array([float(r["p"]) for r in csv.DictReader(fh) if r["label"] == "0"])
    cv = json.loads((WEIGHTS / "cv.json").read_text())
    seconds: list[float] = []
    tuning = []
    for name in normals:
        s, t = window_scores(Path("cache/distress/clips") / name)
        tuning.append(max(s))
        seconds += t
    tuning = np.array(tuning)
    potential = max(cv["threshold"], budget(tuning, 0.10))
    critical = max(potential, budget(nonfight, 0.01))
    meva = {"windows": 0, "windows_at_potential": 0, "windows_at_critical": 0, "two_in_a_row": 0, "videos": 0}
    for video in sorted(Path("cache/normal/meva").glob("*.avi")):
        s, t = window_scores(video)
        seconds += t
        hit = [x >= potential for x in s]
        meva["videos"] += 1
        meva["windows"] += len(s)
        meva["windows_at_potential"] += sum(hit)
        meva["windows_at_critical"] += sum(x >= critical for x in s)
        meva["two_in_a_row"] += sum(a and b and not (i and hit[i - 1]) for i, (a, b) in enumerate(zip(hit, hit[1:])))
        print(video.name, len(s), sum(hit), flush=True)
    result = {"data_source": "normal distress tuning clips, RWF out-of-fold non-fights, MEVA normal footage",
              "violence_potential": potential, "violence_critical": critical, "cv_threshold": cv["threshold"],
              "tuning_normals": len(tuning), "tuning_flagged": float((tuning >= potential).mean()),
              "oof_nonfight_at_potential": float((nonfight >= potential).mean()),
              "oof_nonfight_at_critical": float((nonfight >= critical).mean()), "meva": meva,
              "seconds_per_window_cpu": {"median": float(np.median(seconds)), "p95": float(np.percentile(seconds, 95)),
                                         "n": len(seconds)}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    demo = yaml.safe_load(Path("configs/demo.yaml").read_text())
    old = dict(demo["thresholds"])
    demo.update(name=Path(a.config).stem.replace("_", "-"), violence_model="videomae", results="configs/demo_results_new.json",
                recorded="cache/demo_runs_new",
                fallback={"weights": demo["weights"]["violence"], "violence_potential": old["violence_potential"],
                          "violence_critical": old["violence_critical"]})
    demo["weights"]["violence"] = str(WEIGHTS)
    demo["sha256"]["violence"] = hashlib.sha256((WEIGHTS / "final.pt").read_bytes()).hexdigest()
    demo["thresholds"].update(violence_potential=potential, violence_critical=critical)
    Path(a.config).write_text(
        f"# Violence model {WEIGHTS} (scripts/overnight/calibrate_videomae.py). demo.yaml is unchanged.\n"
        + yaml.safe_dump(demo, sort_keys=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""E7: does a larger pose model make the fall classifier better?

    python scripts/e7_pose_models.py track --weights weights/yolov8s-pose.pt --name yolov8s   # hours; resumable
    python scripts/e7_pose_models.py evaluate                                                 # seconds

`track` re-tracks the 230 distress clips already used for the fall classifier (tuning clips plus GMDCSA24 subjects 1
and 4, now training data) with another YOLO pose model and the same DeepSORT settings, and saves keypoints under
cache/e7_pose/<name>/. `evaluate` runs the live fall protocol on every cache: leave-one-subject-out forest on
the same features, pooled out-of-fold scores, recall at a 5% false-alarm rate on the normal clips, AUC.
CAUCAFall is not used. Writes outputs/experiments/<date>_e7_pose_models/summary.json.

Adoption rule (docs/IMPROVE_PLAN.md, fixed before results): a pose model replaces yolov8n-pose if pooled recall at
5% false alarms rises by at least 8 points, AUC does not fall, and its tracking runs at 6 frames/s or more here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASELINE = "yolov8n"
BASE_DIRS = ("cache/distress_keypoints/fall_tuning", "cache/distress_keypoints/heldout/falls")
CLIPS = Path("cache/distress/clips")
CACHE = Path("cache/e7_pose")
MIN_GAIN, MIN_FPS = 0.08, 6.0


def subject_of() -> dict[str, str]:
    """clip path -> 'source_subject', from the manifest (as in scripts/train_fall_classifier.py)."""
    import csv

    with open(CLIPS / "manifest.csv", newline="") as fh:
        return {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}


def baseline_files() -> list[Path]:
    """The 230 keypoint files of the live pose model; they define which clips every candidate is run on."""
    return [f for d in BASE_DIRS for f in sorted(Path(d).glob("*.json"))]


def track(weights: str, name: str) -> None:
    """Track every clip with `weights`, one JSON per clip under cache/e7_pose/<name>/ (skips finished clips)."""
    import torch

    from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    detector = yolo_pose_detector(weights, device)
    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    speed_file = out / "_speed.json"
    speed = json.loads(speed_file.read_text()) if speed_file.is_file() else {"frames": 0, "seconds": 0.0}
    files = baseline_files()
    for n, f in enumerate(files, 1):
        target = out / f"{f.parent.name}__{f.name}"
        if target.is_file():
            continue
        meta = json.loads(f.read_text())
        t0 = time.perf_counter()
        tracked = track_video(CLIPS / meta["path"], detector, deepsort_tracker())
        speed["seconds"] += time.perf_counter() - t0
        speed["frames"] += tracked["num_frames"]
        target.write_text(json.dumps(to_json(tracked, path=meta["path"], label=meta["label"])))
        speed_file.write_text(json.dumps(speed))
        print(f"{n}/{len(files)} {meta['path']}  {speed['frames'] / speed['seconds']:.1f} fps overall", flush=True)


def loso_scores(clips: list[dict], cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-subject-out out-of-fold fall scores (forest, as live) and labels."""
    from sklearn.ensemble import RandomForestClassifier

    from src.person.fall_classifier import clip_features, clip_score

    y = np.array([c["label"] for c in clips])
    subject = subject_of()
    groups = np.array([subject[c["path"]] for c in clips])
    usable = [clip_features(c, cfg) for c in clips]
    oof = np.zeros(len(clips))
    for g in np.unique(groups):
        fit = [i for i in range(len(clips)) if groups[i] != g and usable[i]]
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                       random_state=42).fit(np.stack([usable[i][0] for i in fit]), y[fit])
        for i in np.where(groups == g)[0]:
            oof[i] = clip_score(model, clips[i], cfg)
    return oof, y


def recall_at_fpr(oof: np.ndarray, y: np.ndarray, fpr: float = 0.05) -> float:
    """Share of falls scoring above the threshold that lets `fpr` of normal clips through."""
    thr = np.quantile(oof[y == 0], 1 - fpr, method="higher")
    return float((oof[y == 1] > thr).mean())


def evaluate() -> None:
    """Compare the live model's cache with every candidate cache."""
    from sklearn.metrics import roc_auc_score

    from src.person.pose_rules import load_pose_rules_config

    cfg = load_pose_rules_config()
    sets = {BASELINE: baseline_files()} | {d.name: sorted(d.glob("[!_]*.json")) for d in sorted(CACHE.glob("*"))
                                             if d.is_dir()}
    report: dict = {"data_source": "UR Fall + GMDCSA24 distress clips (230, leave one subject out); CAUCAFall not used",
                    "rule": {"min_recall_gain_at_5pct_fpr": MIN_GAIN, "min_tracking_fps": MIN_FPS}, "models": {}}
    for name, files in sets.items():
        if name != BASELINE and len(files) < len(baseline_files()):
            print(f"{name}: {len(files)}/{len(baseline_files())} clips tracked so far, skipped")
            continue
        clips = [json.loads(f.read_text()) for f in files]
        oof, y = loso_scores(clips, cfg)
        entry = {"clips": len(clips), "falls": int(y.sum()), "auc": float(roc_auc_score(y, oof)),
                 "recall_at_5pct_fpr": recall_at_fpr(oof, y), "recall_at_10pct_fpr": recall_at_fpr(oof, y, 0.10)}
        speed = CACHE / name / "_speed.json"
        if speed.is_file():
            s = json.loads(speed.read_text())
            entry["tracking_fps"] = s["frames"] / s["seconds"]
        report["models"][name] = entry
    base = report["models"][BASELINE]
    for name, e in report["models"].items():
        if name != BASELINE:
            gain = e["recall_at_5pct_fpr"] - base["recall_at_5pct_fpr"]
            e["gain_vs_baseline"] = gain
            e["adopt"] = bool(gain >= MIN_GAIN and e["auc"] >= base["auc"] and e.get("tracking_fps", 0) >= MIN_FPS)
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_e7_pose_models")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["models"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("track")
    t.add_argument("--weights", required=True)
    t.add_argument("--name", required=True)
    sub.add_parser("evaluate")
    a = ap.parse_args()
    track(a.weights, a.name) if a.cmd == "track" else evaluate()


if __name__ == "__main__":
    main()

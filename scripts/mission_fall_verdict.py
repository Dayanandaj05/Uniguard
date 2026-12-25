"""Apply rule S4-V: the video fall model against the live forest, both judged in 5 s windows on development videos.

    python scripts/mission_fall_verdict.py --windows cache/kaggle_runs/m-fall-judge/out/windows.csv \
        --runs cache/kaggle_runs/m-fall-train2/out --out outputs/mission/fall_verdict.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mission_fall_eval import FOLDS, combine, threshold_at, videos  # noqa: E402

from src.features.windows import window_bounds  # noqa: E402
from src.person.fall_classifier import load_fall_model, track_features  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

LIVE_MODEL, LIVE_THRESHOLD = "cache/demo_models/fall_classifier.joblib", 0.649966


def normals_threshold(runs: Path) -> float:
    """10% of the normal videos of the leave-one-dataset-out scores (both views combined)."""
    normals = []
    for fold, names in FOLDS.items():
        full, crop = (videos(runs / f"lodo_{v}_{fold}.csv") for v in ("full", "crop"))
        both = combine(full, crop)
        normals += [s for (d, _), (y, s) in both.items() if d in names and y == 0]
    return threshold_at(np.array(normals))


def key_of(clip: dict) -> tuple[str, str]:
    """The judge job's (dataset, video) for a keypoint file."""
    if clip["source"] == "caucafall":
        return "cauca", clip["path"]
    m = re.match(r"test/gmdcsa24_s([14])_(fall|normal)_(\d+)\.mp4", clip["path"])
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        original = next(r["original"] for r in csv.DictReader(fh) if r["clip"] == clip["path"])
    number = re.search(r"/(\d+)\.mp4$", original)[1]
    return "gmdcsa", f"Subject_{m[1]}/{'Fall' if m[2] == 'fall' else 'ADL'}/{number}"


def forest_score(model, clip: dict, cfg: dict) -> float:
    fps = float(clip["fps"])
    feats = [f for s, e in window_bounds(int(clip["num_frames"]), fps) for t in clip["tracks"]
             if (f := track_features(np.asarray(t)[s:e], fps, cfg)) is not None]
    return float(model.predict_proba(np.stack(feats))[:, 1].max()) if feats else 0.0


def rates(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    return {"videos": int(len(y)), "falls": int(y.sum()), "caught": float((s[y == 1] >= t).mean()),
            "false_alarms": float((s[y == 0] >= t).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    cfg = load_pose_rules_config()
    best: dict[tuple[str, str], list[float]] = {}
    with a.windows.open(newline="") as fh:
        for r in csv.DictReader(fh):
            top = best.setdefault((r["dataset"], r["video"]), [0.0, 0.0])
            top[0], top[1] = max(top[0], float(r["full"])), max(top[1], float(r["crop"]))
    full = {k: (0, v[0]) for k, v in best.items()}
    crop = {k: (0, v[1]) for k, v in best.items()}
    video_score = {k: s for k, (_, s) in combine(full, crop).items()}
    threshold = normals_threshold(a.runs)
    model = load_fall_model(LIVE_MODEL)["model"]
    clips = [json.loads(f.read_text()) for d in ("cache/distress_keypoints/cauca", "cache/distress_keypoints/heldout/falls")
             for f in sorted(Path(d).glob("*.json"))]
    results = {}
    for name in ("cauca", "gmdcsa"):
        rows = [(c["label"], video_score.get(key_of(c)), forest_score(model, c, cfg))
                for c in clips if key_of(c)[0] == name]
        missing = sum(v is None for _, v, _ in rows)
        rows = [r for r in rows if r[1] is not None]
        y = np.array([r[0] for r in rows])
        results[name] = {"video_model": rates(y, np.array([r[1] for r in rows]), threshold),
                         "live_forest": rates(y, np.array([r[2] for r in rows]), LIVE_THRESHOLD), "missing": missing}
    mean = {m: {k: float(np.mean([results[n][m][k] for n in results])) for k in ("caught", "false_alarms")}
            for m in ("video_model", "live_forest")}
    new, old = mean["video_model"], mean["live_forest"]
    flagged = {v: sum(s >= threshold for (d, _), (_, s) in combine(videos(a.runs / "final_full.csv"),
                                                                   videos(a.runs / "final_crop.csv")).items() if d == "meva")
               for v in ("check_videos",)}
    better = ((new["caught"] >= old["caught"] + 0.10 and new["false_alarms"] <= old["false_alarms"])
              or (new["false_alarms"] <= old["false_alarms"] - 0.10 and new["caught"] >= old["caught"]))
    out = {"data_source": "CAUCAFall and GMDCSA24 subjects 1 and 4 (development), 5 s windows; MEVA check cameras",
           "video_threshold": threshold, "forest_threshold": LIVE_THRESHOLD, "per_dataset": results, "mean": mean,
           "meva_check_videos_flagged_by_video_model": int(flagged["check_videos"]),
           "rule_recall_part": bool(better)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Freeze the live demo: pick the fall threshold from training data, then write configs/demo.yaml.

    python scripts/demo/build_config.py

Fall threshold: the highest one whose leave-one-subject-out recall on the training clips (UR Fall, GMDCSA24) is at least
0.85. Its cost is measured on the normal training clips and on the MEVA surveillance footage. Violence and suspicious
thresholds are today's live values. CAUCAFall, RWF test and UCF test are not opened here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.windows import window_bounds  # noqa: E402
from src.person.fall_classifier import load_fall_model, track_features  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402
from tune_alarms import fall_scores  # noqa: E402

WEIGHTS = {"pose": "weights/yolov8n-pose.pt", "violence": "weights/cata_rwf.pt",
           "suspicious": "weights/person_crime.pt", "fall": "cache/demo_models/fall_classifier.joblib"}
TARGET_RECALL = 0.85


def meva_fall_tracks(model, cfg, threshold: float) -> tuple[int, float]:
    """Tracks with at least one window at or above the threshold, and hours of footage."""
    hits, seconds = 0, 0.0
    for f in sorted(Path("cache/alarms/meva").glob("*.json")):
        clip = json.loads(f.read_text())
        fps = clip["fps"]
        seconds += clip["num_frames"] / fps
        for track in clip["tracks"]:
            k = np.asarray(track)
            feats = [x for s, e in window_bounds(clip["num_frames"], fps)
                     if (x := track_features(k[s:e], fps, cfg)) is not None]
            hits += bool(feats) and float(model.predict_proba(np.stack(feats))[:, 1].max()) >= threshold
    return hits, seconds / 3600


def main() -> None:
    cfg = load_pose_rules_config()
    saved = load_fall_model(WEIGHTS["fall"])
    oof, y = fall_scores(cfg)
    threshold = float(np.sort(oof[y == 1])[int((1 - TARGET_RECALL) * (y == 1).sum())])
    rows = {}
    for name, t in (("previous_live", float(saved["threshold"])), ("demo", threshold)):
        hits, hours = meva_fall_tracks(saved["model"], cfg, t)
        rows[name] = {"threshold": t, "recall_loso": float((oof[y == 1] >= t).mean()),
                      "false_alarm_rate_loso": float((oof[y == 0] >= t).mean()),
                      "meva_tracks_flagged": hits, "meva_hours": hours}
    Path("outputs/overnight").mkdir(parents=True, exist_ok=True)
    Path("outputs/overnight/demo_fall_threshold.json").write_text(json.dumps(
        {"data_source": "UR Fall + GMDCSA24 leave-one-subject-out (230 clips); MEVA normal footage", **rows}, indent=2))
    sha = {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in WEIGHTS.items()}
    demo = {"name": "demo-safe", "weights": WEIGHTS, "sha256": sha, "violence_model": "cata",
            "window_seconds": 5.0, "stride_seconds": 2.5,
            "thresholds": {"violence_potential": json.loads(Path("configs/cata_thresholds.json").read_text())["t1_potential"],
                           "violence_critical": json.loads(Path("configs/cata_thresholds.json").read_text())["t2_critical"],
                           "fall": round(threshold, 6), "suspicious": 0.965309500694275},
            "fall_threshold_cost": rows["demo"]}
    Path("configs/demo.yaml").write_text(
        "# Pinned live demo (written by scripts/demo/build_config.py). Later work uses new files; do not edit.\n"
        + yaml.safe_dump(demo, sort_keys=False))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

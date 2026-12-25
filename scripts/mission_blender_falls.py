"""Does adding SIMULATED falls to the keypoint fall classifier help on REAL footage? (mission S5, Use B)

    python scripts/mission_blender_falls.py --sim cache/mission/blender/falls --out outputs/mission/blender_falls.json

A = the real training clips (UR Fall, GMDCSA24 subjects 2 and 3, Le2i); B = the same plus the Blender clips
(falls against slow lie-downs, picking up and loitering). Random forest, 3 seeds, threshold at 5% false alarms from
leave-one-group-out scores on the training clips. Judged on CAUCAFall (real, development). Writes no model.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fall_more_data as base  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

from src.person.fall_classifier import clip_features, clip_score  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

SEEDS = (0, 1, 2)


def extract(sim: Path, cache: Path) -> list[dict]:
    """The app's detector and tracker on every simulated clip; cached as the real keypoint files are."""
    from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector

    detector = None
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for video in sorted(sim.glob("*.mp4")):
        target = cache / f"{video.stem}.json"
        if not target.is_file():
            detector = detector or yolo_pose_detector("weights/yolov8n-pose.pt", "mps")
            kind = json.loads(video.with_suffix(".json").read_text())["kind"]
            result = track_video(video, detector, deepsort_tracker())
            target.write_text(json.dumps(to_json(result, path=video.name, label=int(kind == "fall"), source="blender",
                                                 subject="blender")))
        out.append(json.loads(target.read_text()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    cfg = load_pose_rules_config()
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        subject = {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}
    old, le2i, cauca = base.load(base.OLD), base.load([base.LE2I]), base.load([base.CAUCA])
    sim = extract(a.sim, Path("cache/mission/blender_keypoints"))
    real = old + le2i
    clips = real + sim
    # the simulated clips are split into 5 groups so that their threshold scores are out of fold too
    groups = np.array([subject[c["path"]] for c in old] + [f"le2i_{c['subject']}" for c in le2i]
                      + [f"sim_{i % 5}" for i in range(len(sim))])
    feats = [clip_features(c, cfg) for c in clips]
    yc = np.array([c["label"] for c in cauca])
    rows = {"A_real": [], "B_real_plus_blender": []}
    for seed in SEEDS:
        base.make = lambda seed=seed: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                             class_weight="balanced", random_state=seed)
        for name, idx in (("A_real", list(range(len(real)))), ("B_real_plus_blender", list(range(len(clips))))):
            # threshold from REAL held-out clips only, so both arms spend the same budget on the same footage
            keep = np.array(idx)
            scores = []
            for g in np.unique(groups[:len(real)]):
                model = base.fit(clips, feats, [i for i in keep if groups[i] != g])
                scores += [clip_score(model, clips[i], cfg) for i in range(len(real))
                           if groups[i] == g and clips[i]["label"] == 0]
            threshold = base.threshold_for(np.array(scores), base.BUDGET)
            model = base.fit(clips, feats, idx)
            s = np.array([clip_score(model, c, cfg) for c in cauca])
            rows[name].append(dict(base.rates(yc, s, threshold), seed=seed))
            print(name, seed, rows[name][-1], flush=True)
    mean = {n: {k: float(np.mean([r[k] for r in v])) for k in ("recall", "false_alarm_rate", "auc")}
            for n, v in rows.items()}
    gain = mean["B_real_plus_blender"]["recall"] - mean["A_real"]["recall"]
    adopt = gain >= 0.10 and mean["B_real_plus_blender"]["false_alarm_rate"] <= mean["A_real"]["false_alarm_rate"]
    out = {"data_source": "trained on UR Fall + GMDCSA24 + Le2i (+ SIMULATED Blender clips in B); judged on CAUCAFall (real)",
           "real_clips": len(real), "simulated_clips": len(sim), "simulated_falls": int(sum(c["label"] for c in sim)),
           "simulated_with_a_usable_track": int(sum(bool(f) for f in feats[len(real):])),
           "mean": mean, "per_seed": rows, "recall_gain": gain, "decision": "adopt B" if adopt else "keep real only"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("mean", "recall_gain", "decision", "simulated_clips")}, indent=1))


if __name__ == "__main__":
    main()

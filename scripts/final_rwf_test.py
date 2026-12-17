"""FINAL RWF-2000 test comparison (own vs VideoMAE vs fall vs fused). Daya runs this, once.

Submit with:
    python scripts/kaggle_job.py --user dayanandaj --name final-rwf-test \
        --datasets vulamnguyen/rwf2000 -- scripts/final_rwf_test.py --confirm_frozen
Computes everything from the test videos with the frozen models and thresholds.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--confirm_frozen", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.confirm_frozen:
        raise SystemExit("Refusing to touch the RWF test set without --confirm_frozen.")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=True)
    import torch
    import torchvision
    from ultralytics import YOLO

    from eval_system import compare
    from fusion_features import person_count, videomae_scorer
    from src.features.runtime import ViolenceScorer, read_windows
    from src.features.windows import sample_indices, window_bounds
    from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector
    from src.fusion.category import CategoryFusion
    from src.person.pose_rules import load_pose_rules_config
    from train_fusion import fall_score

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("val/Fight")})
    assert len(roots) == 1, roots
    torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    YOLO("yolov8n-pose.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector, scorer, pretrained = yolo_pose_detector("yolov8n-pose.pt", device), ViolenceScorer(), videomae_scorer(device)
    cfg, rows = load_pose_rules_config(), []
    from fusion_features import all_frames

    for video in sorted(roots[0].glob("val/*/*.avi")):
        tracked = track_video(video, detector, deepsort_tracker())
        bounds = window_bounds(tracked["num_frames"], tracked["fps"])
        feats, frames = [scorer.features(w) for w in read_windows(video, bounds)], all_frames(video)
        tmp = out / "tracks.json"
        tmp.write_text(json.dumps(to_json(tracked)))
        rows.append({"path": video.name, "label": int(video.parent.name == "Fight"),
                     "own": max(scorer.score(*x)[0] for x in feats),
                     "pretrained": max(pretrained([frames[s + int(j)] for j in sample_indices(e - s)]) for s, e in bounds),
                     "fall": fall_score(tmp, cfg), "motion": float(np.mean([x[1].mean() for x in feats])),
                     "person_count": person_count(tracked["boxes"])})
        if len(rows) % 50 == 0:
            print(len(rows), flush=True)
    (out / "tracks.json").unlink()
    df = pd.DataFrame(rows)
    df.to_csv(out / "system_rwf_test.csv", index=False)
    result = {"data_source": "RWF-2000 official val as test", "n": len(df),
              "systems": compare(df, CategoryFusion.load("cache/fusion/category_fusion.joblib"))}
    (out / "system_rwf_test.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

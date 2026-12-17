"""FINAL RWF-2000 test comparison: own BiLSTM vs old VideoMAE vs fine-tuned VideoMAE vs the deployed system.

Daya runs this, once, after a --smoke run has passed:
    python scripts/kaggle_job.py --user dayanandaj --name final-rwf-test --datasets vulamnguyen/rwf2000 \
        --kernels dayanandaj/uniguard-finetune-vmae -- scripts/final_rwf_test.py --confirm_frozen
--smoke uses 4 TRAINING clips and never opens the test folder. Models and thresholds are fixed beforehand.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OLD_THRESHOLD = 0.985    # max-F1 on validation, old VideoMAE (e2_videomae_summary.json)
NEW_THRESHOLD = 0.306    # max-F1 on validation, fine-tuned (finetune val_scores.csv)


def find_weights() -> Path:
    hits = sorted(Path("/kaggle/input").rglob("videomae_finetuned.pt"))
    if hits:
        return hits[0]
    archive = sorted(Path("/kaggle/input").rglob("out.zip"))
    assert len(archive) == 1, f"fine-tuned weights not attached: {archive}"
    with zipfile.ZipFile(archive[0]) as z:
        return Path(z.extract("videomae_finetuned.pt", "/kaggle/temp/weights"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--confirm_frozen", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "scikit-learn==1.9.1"], check=True)
    import torch
    import torchvision
    from ultralytics import YOLO

    from eval_system import metrics
    from fusion_features import all_frames, videomae_scorer
    from src.features.runtime import ViolenceScorer, read_windows
    from src.features.videomae import finetuned_scorer
    from src.features.windows import sample_indices, window_bounds
    from src.fusion.alerts import load_alerts_config
    from src.fusion.category import VideoMAEOrFall
    from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector
    from src.person.fall_classifier import load_fall_model, video_fall_score
    from src.person.pose_rules import load_pose_rules_config

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
    assert len(roots) == 1, roots
    torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    YOLO("yolov8n-pose.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = yolo_pose_detector("yolov8n-pose.pt", device)
    own, old, new = ViolenceScorer(), videomae_scorer(device), finetuned_scorer(device, find_weights())
    cfg, fall_model, system = load_pose_rules_config(), load_fall_model(), VideoMAEOrFall()
    assert fall_model is not None
    if a.smoke:
        videos = [v for c in ("Fight", "NonFight") for v in sorted((roots[0] / "train" / c).glob("*.avi"))[:2]]
    else:
        videos = sorted(roots[0].glob("val/*/*.avi"))
    rows = []
    for video in videos:
        tracked = track_video(video, detector, deepsort_tracker())
        bounds = window_bounds(tracked["num_frames"], tracked["fps"])
        frames = all_frames(video)
        picks = [[frames[s + int(j)] for j in sample_indices(e - s)] for s, e in bounds]
        rows.append({"path": video.name, "label": int(video.parent.name == "Fight"),
                     "own": max(own.score(*own.features(w))[0] for w in read_windows(video, bounds)),
                     "videomae_old": max(old(p) for p in picks), "videomae_finetuned": max(new(p) for p in picks),
                     "fall": video_fall_score(tracked, bounds, cfg, fall_model)})
        if len(rows) % 50 == 0:
            print(len(rows), flush=True)
    df = pd.DataFrame(rows)
    X = np.zeros((len(df), 5))
    X[:, 1], X[:, 2] = df.videomae_finetuned, df.fall
    df["system"] = system.predict_proba(X)
    df.to_csv(out / "system_rwf_test.csv", index=False)
    if a.smoke:
        print(df.to_string())
        return
    own_t = float(np.mean([json.loads(Path(f"cache/uniguard_out/results/e1_attn_seed{s}.json").read_text())
                           ["val"]["threshold"] for s in (0, 1, 2)]))
    thresholds = {"own": own_t, "videomae_old": OLD_THRESHOLD, "videomae_finetuned": NEW_THRESHOLD,
                  "system": load_alerts_config().t1_potential}
    result = {"data_source": "RWF-2000 official val as test", "n": len(df),
              "systems": {k: metrics(df.label.to_numpy(), df[k].to_numpy(), t) for k, t in thresholds.items()}}
    (out / "system_rwf_test.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

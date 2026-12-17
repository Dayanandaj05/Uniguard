"""Per-clip fusion inputs and person tracks for RWF VALIDATION clips and distress TUNING clips.

Meant to run on Kaggle (GPU). Never reads either test set. Scores are the maximum over windows.
The fall score is not computed here: tracks are saved so it can follow the tuned thresholds.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.runtime import ViolenceScorer, read_windows
from src.features.windows import sample_indices, window_bounds
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector

MODEL_ID = "lmazzon70/videomae-base-short-finetuned-rwf2000"
SAFE_ID = "lmazzon70_videomae-base-short-finetuned-rwf2000"


def person_count(boxes: list[list]) -> int:
    """Most people visible in any single frame (less sensitive to ID switches than track count)."""
    return max((sum(b is not None for b in frame) for frame in zip(*boxes)), default=0)


def videomae_scorer(device: str):
    """(frames of one window, RGB) -> P(fight), from the old undocumented checkpoint."""
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

    model = VideoMAEForVideoClassification.from_pretrained(MODEL_ID).to(device).eval()
    proc = VideoMAEImageProcessor.from_pretrained(MODEL_ID)
    fight = [int(i) for i, n in model.config.id2label.items() if n.strip().lower() == "fight"]
    if len(fight) != 1:
        raise SystemExit("Cannot tell which output is Fight.")

    @torch.no_grad()
    def score(frames: list[np.ndarray]) -> float:
        x = proc([frames], return_tensors="pt")["pixel_values"].to(device)
        return float(torch.softmax(model(pixel_values=x).logits.float(), -1)[0, fight[0]])

    return score


def all_frames(path: Path) -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rwf_root", required=True)
    ap.add_argument("--run_dir", required=True, help="folder with splits/, rwf_features/train.npz, results/, ckpt/")
    ap.add_argument("--videomae_val", default=f"outputs/results/videomae/preds_val_{SAFE_ID}.csv")
    ap.add_argument("--distress_dir", required=True, help="folder with manifest.csv and the tuning clips")
    ap.add_argument("--pose_weights", default="yolov8n-pose.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out, run = Path(a.out), Path(a.run_dir)
    (out / "tracks").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not Path(a.pose_weights).is_file():
        from ultralytics import YOLO

        YOLO(a.pose_weights)  # downloads on Kaggle
    detector = yolo_pose_detector(a.pose_weights, device)

    split = pd.read_csv(run / "splits" / "rwf_split.csv")
    val = split[split["split"] == "val"]
    own = pd.concat([pd.read_csv(run / "results" / f"preds_val_attn_seed{s}.csv") for s in (0, 1, 2)])
    own = own.groupby("path")["score"].mean()
    vmae = pd.read_csv(a.videomae_val).set_index("path")["score"]
    cache = np.load(run / "rwf_features" / "train.npz")
    motion = {str(p): float(m.mean()) for p, m in zip(cache["paths"], cache["motion"])}

    jobs = [(Path(a.rwf_root) / r.path, dict(path=r.path, source="rwf", label=int(r.label), group=f"rwf_{r.group}",
             own=float(own[r.path]), pretrained=float(vmae[r.path]), motion=motion[r.path]))
            for r in val.itertuples(index=False)]
    with open(Path(a.distress_dir) / "manifest.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "tuning":
                continue
            group = r["source"] if r["subject"] == "unknown" else f"{r['source']}_s{r['subject']}"
            jobs.append((Path(a.distress_dir) / Path(r["clip"]).name,
                         dict(path=r["clip"], source=r["source"], label=int(r["label"]), group=group)))
    if a.limit:
        jobs = jobs[: a.limit] + jobs[-a.limit:]

    missing = [str(v) for v, _ in jobs if not v.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} videos not found, e.g. {missing[:3]}")
    jobs.sort(key=lambda j: j[1]["source"] == "rwf")  # distress first: its extra steps fail early
    scorer = ViolenceScorer(run, device="cpu") if _ensure_mobilenet() else None
    pretrained = videomae_scorer(device)
    rows = []
    for i, (video, row) in enumerate(jobs, 1):
        tracked = track_video(video, detector, deepsort_tracker())
        row["person_count"] = person_count(tracked["boxes"])
        if row["source"] != "rwf":
            bounds = window_bounds(tracked["num_frames"], tracked["fps"])
            feats = [scorer.features(w) for w in read_windows(video, bounds)]
            frames = all_frames(video)
            row["own"] = max(scorer.score(*f)[0] for f in feats)
            row["motion"] = float(np.mean([f[1].mean() for f in feats]))
            row["pretrained"] = max(pretrained([frames[s + int(j)] for j in sample_indices(e - s)])
                                    for s, e in bounds)
        name = f"{i:04d}.json"
        row["tracks_file"] = f"tracks/{name}"
        (out / "tracks" / name).write_text(json.dumps(to_json(tracked, path=row["path"], label=row["label"])))
        rows.append(row)
        if i % 20 == 0 or i == len(jobs):
            print(f"{i}/{len(jobs)}", flush=True)
            pd.DataFrame(rows).to_csv(out / "features.csv", index=False)


def _ensure_mobilenet() -> bool:
    """Fetch the ImageNet weights (Kaggle has internet; locally they must already be cached)."""
    import torchvision

    torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    return True


if __name__ == "__main__":
    main()

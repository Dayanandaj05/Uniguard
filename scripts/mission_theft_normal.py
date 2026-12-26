"""Theft as "unusual for this shop", from appearance and motion (mission S6, rule S6-N).

    python scripts/mission_theft_normal.py --videos cache/locked/shop --out outputs/mission/theft_normal_mnnit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import CLIPModel, CLIPProcessor, VideoMAEModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mission_clip_theft import MODEL as CLIP, ORDINARY, THEFT, frames_of  # noqa: E402
from mission_fall_train import MEAN, STD  # noqa: E402
from mission_theft_video import windows  # noqa: E402

VIDEOMAE = "MCG-NJU/videomae-base-finetuned-kinetics"
FOLDS, NEAREST, SEED = 5, 5, 42


def embed(model, clip: list, device: str) -> np.ndarray:
    """Unit-length mean token of 16 JPEG frames."""
    frames = np.stack([cv2.resize(cv2.imdecode(b, 1), (224, 224)) for b in clip])[..., ::-1].astype(np.float32) / 255
    x = torch.from_numpy(((frames - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32))[None].to(device)
    with torch.no_grad():
        v = model(pixel_values=x).last_hidden_state.mean(1)[0].cpu().numpy()
    return v / np.linalg.norm(v)


def distances(feats: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Per clip: highest window distance to the normal windows of other clips."""
    fold = np.full(len(y), -1)
    normal = np.random.default_rng(SEED).permutation(np.flatnonzero(y == 0))
    for k in range(FOLDS):
        fold[normal[k::FOLDS]] = k
    out = np.zeros((len(y), FOLDS))
    for k in range(FOLDS):
        bank = np.concatenate([feats[i] for i in normal if fold[i] != k])
        for i, f in enumerate(feats):
            out[i, k] = np.sort(1 - f @ bank.T, axis=1)[:, :NEAREST].mean(1).max()
    return np.where(y == 0, out[np.arange(len(y)), np.maximum(fold, 0)], out.mean(1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    detector = YOLO("weights/yolov8n.pt")
    video_model = VideoMAEModel.from_pretrained(VIDEOMAE).eval().to(device)
    clip_model, processor = CLIPModel.from_pretrained(CLIP).eval().to(device), CLIPProcessor.from_pretrained(CLIP)
    y, words, feats, skipped = [], [], [], 0
    for video in sorted(a.videos.rglob("*.mp4")):
        got, frames = windows(video, detector), frames_of(video)
        if not got or not frames:
            skipped += 1
            continue
        feats.append(np.stack([embed(video_model, w, device) for w in got]))
        inputs = processor(text=[*THEFT, *ORDINARY], images=frames, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            p = clip_model(**inputs).logits_per_image.softmax(-1)
        words.append(float(p[:, :len(THEFT)].sum(-1).max()))
        y.append(int(video.parent.name.startswith("shoplift")))
        if len(y) % 25 == 0:
            print(len(y), flush=True)
    y, words = np.array(y), np.array(words)
    far = distances(feats, y)
    rank = lambda s: np.searchsorted(np.sort(s[y == 0]), s) / (y == 0).sum()  # noqa: E731  share of normals below
    result = {"data_source": "MNNIT Shoplifting 2022 (staged, one lab shop; development only, seen before)",
              "normal_clips": int((y == 0).sum()), "theft_clips": int(y.sum()), "skipped": skipped}
    for name, s in (("distance", far), ("sentences", words), ("combined", (rank(far) + rank(words)) / 2)):
        limit = float(np.quantile(s[y == 0], 0.95))
        result[name] = {"auc": float(roc_auc_score(y, s)), "caught_at_5pct_false": float((s[y == 1] > limit).mean())}
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

"""Can frozen CLIP tell shoplifting from shopping with words alone? (mission S6, rule S6-C)

    python scripts/mission_clip_theft.py --videos cache/locked/shop --out outputs/mission/clip_theft_mnnit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch16"
THEFT = ("a security camera view of a person stealing from a shop",
         "a person hiding an item inside their clothes in a shop",
         "a person secretly putting an item into their bag in a shop")
ORDINARY = ("a security camera view of a person shopping normally",
            "a person looking at items on a shelf in a shop",
            "a person holding an item in their hand in a shop")
FRAMES = 8


def frames_of(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, max(total - 1, 0), FRAMES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL).eval().to(device)
    processor = CLIPProcessor.from_pretrained(MODEL)
    labels, scores = [], []
    for video in sorted(a.videos.rglob("*.mp4")):
        frames = frames_of(video)
        if not frames:
            continue
        inputs = processor(text=[*THEFT, *ORDINARY], images=frames, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            p = model(**inputs).logits_per_image.softmax(-1)
        labels.append(int(video.parent.name.startswith("shoplift")))
        scores.append(float(p[:, :len(THEFT)].sum(-1).max()))
        if len(scores) % 25 == 0:
            print(len(scores), flush=True)
    y, s = np.array(labels), np.array(scores)
    limit = float(np.quantile(s[y == 0], 0.95))
    result = {"data_source": "MNNIT Shoplifting 2022 (staged, one lab shop; development only, seen before)",
              "model": MODEL, "normal_clips": int((y == 0).sum()), "theft_clips": int(y.sum()),
              "auc": float(roc_auc_score(y, s)), "caught_at_5pct_false": float((s[y == 1] > limit).mean()),
              "frames": FRAMES, "theft_sentences": THEFT, "ordinary_sentences": ORDINARY}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

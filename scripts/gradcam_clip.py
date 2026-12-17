"""Save Grad-CAM images for the most-attended frames of each window of a video."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.runtime import ViolenceScorer, read_windows
from src.features.windows import window_bounds
from src.xai.gradcam import gradcam, overlay


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", default="outputs/gradcam")
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    scorer = ViolenceScorer()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{Path(a.video).parent.name}_{Path(a.video).stem}"
    for i, rgb in enumerate(read_windows(a.video, window_bounds(n, fps))):
        feats, motion = scorer.features(rgb)
        score, attention = scorer.score(feats, motion)
        cams = gradcam(scorer.backbone, scorer.heads, rgb, motion)
        picks = sorted(np.argsort(attention)[::-1][: a.top].tolist())
        strip = np.concatenate([overlay(rgb[j], cams[j]) for j in picks], axis=1)
        cv2.imwrite(str(out / f"{name}_w{i}.jpg"), strip)
        print(f"{name} window {i}: violence {score:.2f}, frames {picks}")


if __name__ == "__main__":
    main()

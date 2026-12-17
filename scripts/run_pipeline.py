"""One command: video -> alerts.json and annotated.mp4. Telegram is never contacted.

Example: python scripts/run_pipeline.py my.mp4 --out outputs/demos/my
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.actions.evidence import save_evidence
from src.app.pipeline import analyse
from src.person.fall_classifier import load_fall_model
from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector
from src.xai.render import render


def load_scorers(video: Path, n_frames: int, fps: float, device: str):
    """(violence, extras, fusion) for this video; each None (reason printed) if it cannot be built."""
    try:
        from scripts.preprocess_rwf import motion_energy
        from src.features.windows import sample_indices
        from src.xai.gradcam import gradcam
        from src.features.runtime import ViolenceScorer, read_windows, window_bounds

        scorer = ViolenceScorer()
    except (FileNotFoundError, ImportError) as exc:
        print(f"violence scorer unavailable: {exc}", file=sys.stderr)
        return None, None, None
    bounds = window_bounds(n_frames, fps)
    windows = read_windows(video, bounds)
    feats = [scorer.features(w) for w in windows]
    violence = lambda i: scorer.score(*feats[i])

    def heat(start: int, end: int):
        picks = start + sample_indices(end - start)
        rgb = read_windows(video, [(start, end)])[0]
        return picks, gradcam(scorer.backbone, scorer.heads, rgb, motion_energy(rgb))

    violence.heat = heat
    try:
        from scripts.fusion_features import all_frames
        from src.features.videomae import finetuned_scorer
        from src.fusion.category import VideoMAEOrFall

        fusion = VideoMAEOrFall()
        pretrained, frames = finetuned_scorer(device), all_frames(video)
    except (FileNotFoundError, ImportError, OSError) as exc:
        print(f"fusion unavailable, using the max rule: {exc}", file=sys.stderr)
        return violence, None, None

    def extras(i: int):
        s, e = bounds[i]
        return pretrained([frames[s + int(j)] for j in sample_indices(e - s)]), float(feats[i][1].mean())

    return violence, extras, fusion


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="weights/yolov8n-pose.pt")
    a = ap.parse_args()
    import torch

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    video, out = Path(a.video), Path(a.out)
    tracked = track_video(video, yolo_pose_detector(a.weights, device), deepsort_tracker())
    violence, extras, fusion = load_scorers(video, tracked["num_frames"], tracked["fps"], device)
    result = analyse(tracked, violence, extras=extras, fusion=fusion, fall_model=load_fall_model())
    out.mkdir(parents=True, exist_ok=True)
    render(video, tracked, result, out / "annotated.mp4")
    save_evidence(video, tracked, result, out / "evidence", getattr(violence, "heat", None))
    (out / "alerts.json").write_text(json.dumps({"data_source": str(video), **result}, indent=2))
    print(f"{len(result['windows'])} windows, {len(result['alerts'])} alerts -> {out}")


if __name__ == "__main__":
    main()

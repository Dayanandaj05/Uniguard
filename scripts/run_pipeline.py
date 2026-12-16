"""One command: video -> alerts.json and annotated.mp4. Telegram is never contacted.

Example: python scripts/run_pipeline.py my.mp4 --out outputs/demos/my
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.app.pipeline import analyse
from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector
from src.xai.render import render


def load_violence(video: Path, n_frames: int, fps: float):
    """Window scorer for this video, or None (with the reason printed) if it cannot be built."""
    try:
        from src.features.runtime import ViolenceScorer, read_windows, window_bounds

        scorer = ViolenceScorer()
    except (FileNotFoundError, ImportError) as exc:
        print(f"violence scorer unavailable: {exc}", file=sys.stderr)
        return None
    windows = read_windows(video, window_bounds(n_frames, fps))
    return lambda i: scorer.score(*scorer.features(windows[i]))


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
    result = analyse(tracked, load_violence(video, tracked["num_frames"], tracked["fps"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "alerts.json").write_text(json.dumps({"data_source": str(video), **result}, indent=2))
    render(video, tracked, result, out / "annotated.mp4")
    print(f"{len(result['windows'])} windows, {len(result['alerts'])} alerts -> {out}")


if __name__ == "__main__":
    main()

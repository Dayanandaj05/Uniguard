"""Both fall models on GMDCSA24 subjects 1 and 4 (development) with the picture made worse. Nothing is tuned.

    python scripts/mission_fall_robust.py --out outputs/mission/fall_robust.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mission_fall_verdict import LIVE_MODEL, LIVE_THRESHOLD, forest_score  # noqa: E402

from src.experts.fall_videomae import VideoFall  # noqa: E402
from src.features.windows import window_bounds  # noqa: E402
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector  # noqa: E402
from src.person.fall_classifier import load_fall_model  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

VIDEO_THRESHOLD = 0.8404227002109349


def worse(frame: np.ndarray, how: str) -> np.ndarray:
    if how == "compressed":
        return cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], 1)
    if how == "dark":
        return (255 * 0.3 * (np.arange(256) / 255.0) ** 1.6).astype(np.uint8)[frame]
    if how == "small":  # the same scene at a third of the size in a grey surround: people three times smaller
        h, w = frame.shape[:2]
        out = np.full_like(frame, 90)
        little = cv2.resize(frame, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
        out[h // 3:h // 3 + little.shape[0], w // 3:w // 3 + little.shape[1]] = little
        return out
    return frame


def write(source: Path, target: Path, how: str) -> None:
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_fps = 5.0 if how == "5fps" else fps
    writer, i, taken = None, 0, 0
    while (got := cap.read())[0]:
        if how != "5fps" or i / fps >= taken / 5.0:
            frame = worse(got[1], how)
            writer = writer or cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), out_fps,
                                               (frame.shape[1], frame.shape[0]))
            writer.write(frame)
            taken += 1
        i += 1
    cap.release()
    writer.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    detector = yolo_pose_detector("weights/yolov8n-pose.pt", device)
    video = VideoFall("weights/mission/fall_video/final_full", "weights/mission/fall_video/final_crop", device)
    forest, cfg = load_fall_model(LIVE_MODEL)["model"], load_pose_rules_config()
    clips = [json.loads(f.read_text()) for f in sorted(Path("cache/distress_keypoints/heldout/falls").glob("*.json"))]
    work = Path("cache/mission/robust")
    work.mkdir(parents=True, exist_ok=True)
    out = {"data_source": "GMDCSA24 subjects 1 and 4 (development), 5 s windows, degraded by this script",
           "clips": len(clips), "forest_threshold": LIVE_THRESHOLD, "video_threshold": VIDEO_THRESHOLD, "conditions": {}}
    for how in ("as recorded", "compressed", "5fps", "small", "dark"):
        rows = []
        for clip in clips:
            target = work / "clip.mp4"
            write(Path("cache/distress/clips") / clip["path"], target, how)
            tracked = to_json(track_video(target, detector, deepsort_tracker()))
            cap, frames = cv2.VideoCapture(str(target)), []
            while (got := cap.read())[0]:
                frames.append(got[1])
            cap.release()
            scores = [video(frames[s:e], np.array([b for t in tracked["boxes"] for b in t[s:e] if b is not None]))
                      for s, e in window_bounds(len(frames), float(tracked["fps"]))]
            rows.append((clip["label"], forest_score(forest, tracked, cfg), max(scores)))
        y = np.array([r[0] for r in rows])
        out["conditions"][how] = {
            name: {"caught": float((s[y == 1] >= t).mean()), "false_alarms": float((s[y == 0] >= t).mean())}
            for name, s, t in (("forest", np.array([r[1] for r in rows]), LIVE_THRESHOLD),
                               ("video", np.array([r[2] for r in rows]), VIDEO_THRESHOLD))}
        print(how, out["conditions"][how], flush=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

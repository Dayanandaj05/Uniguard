"""Keypoints for CAUCAFall (held-out set for the fall classifier; meant for Kaggle).

Eraso, J. et al., CAUCAFall, Mendeley Data, DOI 10.17632/7w7fccy7ky.4 (authors state public domain).
Extracts keypoints only; no rule or model is evaluated here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector

URL = "https://data.mendeley.com/public-api/zip/7w7fccy7ky/download/4"


def describe(member: str) -> dict:
    """Subject, activity and fall label from '.../Subject.N/<activity>/x.avi'."""
    parts = Path(member).parts
    subject = next((p for p in parts if p.lower().startswith("subject")), "unknown")
    activity = parts[-2]
    return {"subject": subject, "activity": activity, "label": int(activity.lower().startswith("fall"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="/kaggle/temp/cauca")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="yolov8n-pose.pt")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    archive = work / "cauca.zip"
    subprocess.run(["curl", "-sSfL", "--http1.1", "--retry", "5", "-C", "-", "-o", str(archive), URL], check=True)
    import torch
    from ultralytics import YOLO

    YOLO(a.weights)  # downloads the weights on Kaggle
    detector = yolo_pose_detector(a.weights, "cuda" if torch.cuda.is_available() else "cpu")
    with zipfile.ZipFile(archive) as z:
        videos = sorted(m for m in z.namelist() if m.lower().endswith((".avi", ".mp4")))
        print(len(videos), "videos", videos[:3], flush=True)
        assert videos, z.namelist()[:20]
        for i, member in enumerate(videos):
            path = Path(z.extract(member, work / "x"))
            info = describe(member)
            result = track_video(path, detector, deepsort_tracker())
            (out / f"cauca_{i:03d}.json").write_text(json.dumps(to_json(result, path=member, source="caucafall", **info)))
            path.unlink()
            if i % 20 == 0:
                print(i, info, flush=True)


if __name__ == "__main__":
    main()

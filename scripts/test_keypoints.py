"""Keypoints for the HELD-OUT pose-rule subjects (meant for Kaggle). Run after thresholds are frozen.

Falls: GMDCSA24 subjects 1 and 4 (authors' GitHub copy). Crouch/arm motion: KTH and UTD test subjects.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_distress_clips import plan_clips
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector

GMDCSA = "https://codeload.github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/tar.gz/refs/heads/master"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="/kaggle/temp/test_raw")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    (out / "falls").mkdir(parents=True, exist_ok=True)
    dest = work / "gmdcsa24" / "x"
    dest.mkdir(parents=True, exist_ok=True)
    archive = work / "g.tar.gz"
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(archive), GMDCSA], check=True)
    with tarfile.open(archive) as t:
        t.extractall(dest, filter="data")
    from ultralytics import YOLO
    import torch

    YOLO("yolov8n-pose.pt")
    detector = yolo_pose_detector("yolov8n-pose.pt", "cuda" if torch.cuda.is_available() else "cpu")
    rows = [r for r in plan_clips(work) if r["split"] == "test"]
    for i, r in enumerate(rows, 1):
        result = track_video(work / str(r["original"]), detector, deepsort_tracker())
        (out / "falls" / (Path(str(r["clip"])).stem + ".json")).write_text(json.dumps(to_json(
            result, path=r["clip"], label=r["label"], source=r["source"], subject=r["subject"])))
    print("fall test clips:", len(rows), flush=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name("action_keypoints.py")), "--split", "test",
                    "--out", str(out / "actions")], check=True)


if __name__ == "__main__":
    main()

"""Download KTH and UTD-MHAD from their authors' sites and extract keypoint tracks (meant for Kaggle)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.action_clips import select
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector

URLS = {"kth_boxing": "https://www.csc.kth.se/cvap/actions/boxing.zip",
        "kth_walking": "https://www.csc.kth.se/cvap/actions/walking.zip",
        "utd": "https://personal.utdallas.edu/~kehtar/UTD-MAD/RGB.zip"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["tuning", "test"], default="tuning")
    ap.add_argument("--work", default="/kaggle/temp/actions")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        dest = work / name
        if not dest.exists():
            subprocess.run(["curl", "-sSfL", "--http1.1", "-C", "-", "--retry", "5", "--retry-all-errors",
                            "-o", str(dest) + ".zip", url], check=True)
            with zipfile.ZipFile(str(dest) + ".zip") as z:
                z.extractall(dest)
    if not Path("yolov8n-pose.pt").is_file():
        from ultralytics import YOLO

        YOLO("yolov8n-pose.pt")
    import torch

    detector = yolo_pose_detector("yolov8n-pose.pt", "cuda" if torch.cuda.is_available() else "cpu")
    jobs = select(work, a.split)
    for i, (path, meta) in enumerate(jobs, 1):
        result = track_video(path, detector, deepsort_tracker())
        (out / f"{meta['source']}_{path.stem}.json").write_text(json.dumps(to_json(result, path=path.name, **meta)))
        if i % 25 == 0 or i == len(jobs):
            print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()

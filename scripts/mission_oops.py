"""OOPS-Fall, the allowed second read (docs/build/PREREG_FINAL.md): both fall models, once (Kaggle GPU).

    python scripts/mission_oops.py --out DIR

818 genuine accidents filmed by hand. Saves, per video, the fall classifier's inputs and the video model's probability.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mission_hare import pose_weights, score_clip, video_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--hours", type=float, default=8.0)
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "deep-sort-realtime", "ultralytics", "transformers"],
                   check=True)
    from night_keypoints import oops_videos
    from src.frontend.tracks import yolo_pose_detector
    from src.person.pose_rules import load_pose_rules_config

    work = Path("/kaggle/temp/oops")
    work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    video, cfg = video_model(work / "models"), load_pose_rules_config()
    pose_weights()
    detector = yolo_pose_detector("yolov8n-pose.pt", "cuda")
    began, failed, done = time.time(), [], 0
    with (a.out / "oops_0.jsonl").open("w") as fh:
        for name, path in oops_videos(work):
            try:
                best, rows = score_clip(path, detector, video, cfg)
                fh.write(json.dumps({"clip": name, "video": best, "features": rows}) + "\n")
                fh.flush()
            except Exception as err:  # one unreadable clip must not lose the run
                failed.append(f"{name}: {type(err).__name__}: {err}")
            done += 1
            if done % 50 == 0:
                print(done, f"{time.time() - began:.0f}s", "failed", len(failed), flush=True)
            if time.time() - began > a.hours * 3600:
                break
    (a.out / "oops_0_done.json").write_text(json.dumps(
        {"data_source": "OOPS-Fall (OmniFall of-itw); CC BY-NC-SA 4.0", "planned": 818, "failed": failed}))


if __name__ == "__main__":
    main()

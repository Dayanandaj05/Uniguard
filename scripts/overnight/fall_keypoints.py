"""Keypoints of CAUCAFall and Le2i with yolov8m-pose (GPU, Kaggle). `--out` gets cauca/ and le2i/."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "deep-sort-realtime"], check=True)
    for name in ("cauca", "le2i"):
        subprocess.run([sys.executable, f"scripts/{name}_keypoints.py", "--weights", "yolov8m-pose.pt",
                        "--out", str(Path(a.out) / name)], check=True)


if __name__ == "__main__":
    main()

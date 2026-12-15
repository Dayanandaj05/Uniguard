"""Environment, MPS acceleration, disk space, and YOLOv8 smoke-test script.

Usage:
    python scripts/check_env.py

Does not touch `data_root` (works offline/unmounted) and avoids Ultralytics
plotting helpers so no extra font downloads are triggered.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

# Allow running `python scripts/check_env.py` directly without PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from src.common.paths import load_paths


def _sync_device(device: str) -> None:
    """Synchronize accelerator queue so wall-clock timing reflects actual execution."""
    if device == "mps":
        torch.mps.synchronize()


def _run_dummy_inference(weights_path: Path, device: str, frame_size: int) -> float:
    """Load a YOLO model into `weights_path` and run one synthetic inference."""
    model = YOLO(str(weights_path))
    dummy_frame = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)

    _sync_device(device)
    t0 = time.perf_counter()
    results = model.predict(source=dummy_frame, device=device, verbose=False)
    _sync_device(device)
    elapsed = time.perf_counter() - t0

    # Access result length to confirm inference produced a valid Results object.
    _ = len(results)
    return elapsed


def main() -> None:
    """Print environment diagnostics and run one dummy inference per YOLO model."""
    paths = load_paths()
    paths.ensure_writable_dirs()

    mps_available = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()
    device = "mps" if mps_available else "cpu"

    disk = shutil.disk_usage(paths.project_root)
    gib = 1024**3

    print(f"Python:      {sys.version.split()[0]}")
    print(f"PyTorch:     {torch.__version__}")
    print(f"MPS built:   {mps_built}")
    print(f"MPS avail:   {mps_available}")
    print(f"Device:      {device}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"OpenCV:      {cv2.__version__}")
    print(
        f"Disk space:  {disk.free / gib:.2f} GiB free / {disk.total / gib:.2f} GiB total "
        f"(at {paths.project_root})"
    )

    # Weights are stored in `weights/` on the Mac internal disk, never in `data/`.
    detect_weights = paths.weights_dir / "yolov8n.pt"
    pose_weights = paths.weights_dir / "yolov8n-pose.pt"

    t_detect = _run_dummy_inference(detect_weights, device=device, frame_size=224)
    print(f"yolov8n.pt dummy inference ({device}):      {t_detect:.4f} s")

    t_pose = _run_dummy_inference(pose_weights, device=device, frame_size=224)
    print(f"yolov8n-pose.pt dummy inference ({device}): {t_pose:.4f} s")


if __name__ == "__main__":
    main()


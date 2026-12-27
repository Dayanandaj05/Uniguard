"""Hands over the face on SIMULATED clips (Blender), the only labelled clips there are for this sign. One GPU job.

    python scripts/distress_simulated.py         # about 4 minutes the first time, seconds after that

Uses the simulated `face` clips (hands at the face for about 8 s) and, as look-alikes, `crouch`, `pass` and `visit`.
Nothing is tuned on them. Writes outputs/distress/simulated_protective.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distress_final import fired  # noqa: E402
from distress_keypoints import extract  # noqa: E402
from src.frontend.tracks import deepsort_tracker, yolo_pose_detector  # noqa: E402

CLIPS, SAVED = ROOT / "cache/mission/blender/logic", ROOT / "cache/distress_sprint/simulated"


def main() -> None:
    SAVED.mkdir(parents=True, exist_ok=True)
    clips = [f for kind in ("face", "crouch", "pass", "visit") for f in sorted(CLIPS.glob(f"{kind}_*.mp4"))]
    todo = [f for f in clips if not (SAVED / f"{f.stem}.npz").is_file()]
    if todo:
        detector = yolo_pose_detector(ROOT / "weights/yolov8n-pose.pt", "mps")
        for f in todo:
            np.savez_compressed(SAVED / f"{f.stem}.npz", **extract(f, detector, deepsort_tracker()))
    rows = [fired(SAVED / f"{f.stem}.npz") for f in clips]
    out = {}
    for kind in ("face", "crouch", "pass", "visit"):
        mine = [r for r in rows if r["clip"].startswith(kind)]
        out[kind] = {"clips": len(mine)} | {s: sum(r["fired"][s]["watch"] for r in mine) for s in ("help", "down", "protective")}
    (ROOT / "outputs/distress/simulated_protective.json").write_text(json.dumps(
        {"data_source": "SIMULATED ONLY (Blender, MPFB, CMU mocap)", "clips_with_each_sign": out, "clips": rows}, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

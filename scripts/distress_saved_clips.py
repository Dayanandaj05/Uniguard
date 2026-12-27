"""Add in-box movement to the fall TUNING clips that were tracked before (CPU only, no detector).

    python scripts/distress_saved_clips.py

Reads cache/distress_keypoints/fall_tuning/*.json and the clips they came from; writes the format of
scripts/distress_keypoints.py to cache/distress_sprint/tune/falls/. The held-out subjects are not in that folder.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.person.stillness import PictureMemory, changed_share  # noqa: E402

SAVED, CLIPS, OUT = ROOT / "cache/distress_keypoints/fall_tuning", ROOT / "cache/distress/clips", ROOT / "cache/distress_sprint/tune/falls"


def convert(path: Path) -> str:
    d = json.loads(path.read_text())
    if not d["path"].startswith("tuning/"):
        return f"SKIPPED (not a tuning clip) {path.name}"
    n = d["num_frames"]
    boxes = np.array([[b if b is not None else [np.nan] * 4 for b in t] for t in d["boxes"]], np.float32).reshape(-1, n, 4)
    motion, memory = np.full(boxes.shape[:2], np.nan, np.float32), PictureMemory()
    cap = cv2.VideoCapture(str(CLIPS / d["path"]))
    read = 0
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        read += 1
        pair = memory.add(i / d["fps"], frame)
        for k in range(len(boxes)) if pair is not None else ():
            if np.isfinite(boxes[k, i]).all():
                share = changed_share(pair[0], pair[1], boxes[k, i], pair[2])
                motion[k, i] = np.nan if share is None else share
    cap.release()
    if read != n:
        return f"FAILED {path.name}: {read} of {n} frames"
    np.savez_compressed(OUT / f"{path.stem}.npz", fps=np.float32(d["fps"]), size=np.array([d["width"], d["height"]]),
                        boxes=boxes, motion=motion, label=d["label"],
                        tracks=np.array(d["tracks"], np.float32).reshape(-1, n, 17, 3).astype(np.float16))
    return "ok"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(convert, sorted(SAVED.glob("*.json"))))
    print(results.count("ok"), "of", len(results), "clips ready")
    print("\n".join(r for r in results if r != "ok"))

"""Second step of the locked scoring: `person down` on normal footage with the movement that the saved tracks lack. CPU, network.

    python scripts/distress_final_movement.py

Rule: PREREG_DISTRESS.md, "Added 27 Dec 20:45". Downloads the MEVA videos (public, CC BY 4.0) that hold a `down` event in
outputs/distress/final.json, measures the change inside every box, and runs the same monitor with the same settings again.
Writes outputs/distress/final_movement.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distress_final import NORMAL, OUT, fired  # noqa: E402
from distress_tune import load  # noqa: E402
from src.person.stillness import PictureMemory, changed_share  # noqa: E402

BASE, KEEP = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13", ROOT / "cache/distress_sprint/meva_check"


def with_movement(number: str) -> dict:
    """Download one video, add its movement to the saved tracks, run the signs again."""
    saved = NORMAL / f"{number}.npz"
    name = str(np.load(saved)["name"])
    day, _, end = name.split(".")[:3]  # the bucket files a video under the hour in which it ends
    video = KEEP / f"{name}.r13.avi"
    if not video.is_file():
        part = video.with_suffix(".part")
        subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "5", "-o", str(part),
                        f"{BASE}/{day}/{end[:2]}/{name}.r13.avi"], check=True)
        part.rename(video)
    clip = load(saved)
    fps, boxes = float(clip["fps"]), clip["boxes"]
    motion, memory, cap, frames = np.full(boxes.shape[:2], np.nan, np.float32), PictureMemory(), cv2.VideoCapture(str(video)), 0
    for i in range(boxes.shape[1]):
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        pair = memory.add(i / fps, frame)
        for k in range(len(boxes)) if pair is not None else ():
            if np.isfinite(boxes[k, i]).all():
                share = changed_share(pair[0], pair[1], boxes[k, i], pair[2])
                motion[k, i] = np.nan if share is None else share
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{number}.npz"
        np.savez(path, fps=clip["fps"], size=clip["size"], boxes=boxes, motion=motion, tracks=clip["tracks"])
        return fired(path) | {"video": name, "frames_read": frames, "frames_tracked": int(boxes.shape[1])}


def main() -> None:
    KEEP.mkdir(parents=True, exist_ok=True)
    first = json.loads(OUT.read_text())
    normal = first["clips"]["normal"]
    numbers = [c["clip"] for c in normal if any("down" in e["signs"] for e in c["events"])]
    with ProcessPoolExecutor(4) as pool:
        again = list(pool.map(with_movement, numbers))
    events = [dict(e, video=c["clip"]) for c in again + [c for c in normal if c["clip"] not in numbers] for e in c["events"]]
    hours = first["results"]["normal"]["hours"]
    out = {"data_source": "MEVA lock videos (used once before, for falls), movement measured from the picture", "hours": hours,
           "videos_measured": [{k: c[k] for k in ("clip", "video", "frames_read", "frames_tracked")} for c in again],
           "before": {k: first["results"]["normal"][k] for k in ("watch_per_hour", "alerts_per_hour")},
           "watch_per_hour": round(sum(not e["alert"] for e in events) / hours, 2),
           "alerts_per_hour": round(sum(e["alert"] for e in events) / hours, 2), "events": events}
    (ROOT / "outputs/distress/final_movement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

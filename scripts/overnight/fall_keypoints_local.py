"""yolov8m-pose keypoints of the 230 UR Fall / GMDCSA24 clips (local, MPS). Resumable."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector  # noqa: E402

OUT = Path("cache/overnight/kp_v8m/urgm")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    detector = yolo_pose_detector("weights/yolov8m-pose.pt", "mps")
    done = 0
    for folder in ("cache/distress_keypoints/fall_tuning", "cache/distress_keypoints/heldout/falls"):
        for f in sorted(Path(folder).glob("*.json")):
            old = json.loads(f.read_text())
            out = OUT / f.name if not (OUT / f.name).exists() else None
            if out is not None:
                result = track_video(Path("cache/distress/clips") / old["path"], detector, deepsort_tracker())
                out.write_text(json.dumps(to_json(result, path=old["path"], label=old["label"])))
                done += 1
                if done % 20 == 0:
                    print(done, flush=True)
    print("done", done, "total", len(list(OUT.glob("*.json"))))


if __name__ == "__main__":
    main()

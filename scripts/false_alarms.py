"""False alarms per hour on MEVA normal footage (CC BY 4.0, mevadata.org).

extract (Kaggle GPU): download the clips, save tracks and per-window violence scores.
score (local): run the alert rules with the current thresholds on those files.
Every alert here counts as false on the assumption that the footage holds only normal activity.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.app.pipeline import analyse

BASE = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-05/"
CLIPS = ["10/2018-03-05.09-55-00.10-00-00.school.G330", "10/2018-03-05.09-55-00.10-00-00.school.G419",
         "11/2018-03-05.11-05-00.11-10-00.school.G419", "10/2018-03-05.10-05-00.10-10-01.school.G420",
         "11/2018-03-05.11-20-01.11-25-01.school.G420", "10/2018-03-05.09-55-01.10-00-01.school.G421",
         "10/2018-03-05.10-45-01.10-50-01.school.G423", "11/2018-03-05.11-10-01.11-15-01.school.G423"]


def extract(out: Path, work: Path) -> None:
    from src.features.runtime import ViolenceScorer, read_windows
    from src.features.windows import window_bounds
    from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector
    import torch
    import torchvision
    from ultralytics import YOLO

    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    YOLO("yolov8n-pose.pt")
    detector = yolo_pose_detector("yolov8n-pose.pt", "cuda" if torch.cuda.is_available() else "cpu")
    scorer = ViolenceScorer()
    for key in CLIPS:
        video = work / (key.split("/")[1] + ".avi")
        if not video.is_file():
            subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(video), BASE + key + ".r13.avi"], check=True)
        tracked = track_video(video, detector, deepsort_tracker())
        bounds = window_bounds(tracked["num_frames"], tracked["fps"])
        violence = [scorer.score(*scorer.features(w))[0] for w in read_windows(video, bounds)]
        (out / f"{video.stem}.json").write_text(json.dumps(to_json(tracked, path=video.name, violence=violence)))
        print(video.stem, len(tracked["tracks"]), "tracks", flush=True)


def summarise(files: list[Path]) -> dict[str, Any]:
    """Alerts per hour for the whole system, the fall rule alone and the violence head alone."""
    modes = ("full", "fall_only", "violence_only")
    totals = {m: 0 for m in modes}
    hours, windows, occupied, per_clip = 0.0, 0, 0, []
    for f in files:
        d = json.loads(f.read_text())
        d["tracks"] = [np.asarray(t, dtype=np.float32) for t in d["tracks"]]
        fn = lambda i, v=d["violence"]: (v[i], None)
        results = {"full": analyse(d, fn), "fall_only": analyse(d),
                   "violence_only": analyse({**d, "track_ids": [], "tracks": [], "boxes": []}, fn)}
        hours += d["num_frames"] / d["fps"] / 3600
        for w in results["full"]["windows"]:
            windows += 1
            occupied += any(any(b is not None for b in bx[w["start_frame"]:w["end_frame"]]) for bx in d["boxes"])
        for m in modes:
            totals[m] += len(results[m]["alerts"])
        per_clip.append({"clip": f.stem, **{m: len(results[m]["alerts"]) for m in modes}})
    return {"data_source": "MEVA school cameras, normal activity (CC BY 4.0)", "hours": hours,
            "windows": windows, "fraction_of_windows_with_a_person": occupied / max(1, windows),
            "alerts": totals, "alerts_per_hour": {m: totals[m] / hours for m in modes}, "per_clip": per_clip,
            "note": "Footage was not hand-checked for abnormal events; all alerts are counted as false."}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["extract", "score"])
    ap.add_argument("--out", required=True, help="extract: tracks folder; score: result JSON")
    ap.add_argument("--work", default="/kaggle/temp/meva")
    ap.add_argument("--tracks", help="score: folder of extracted files")
    a = ap.parse_args()
    if a.mode == "extract":
        extract(Path(a.out), Path(a.work))
    else:
        result = summarise(sorted(Path(a.tracks).glob("*.json")))
        Path(a.out).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

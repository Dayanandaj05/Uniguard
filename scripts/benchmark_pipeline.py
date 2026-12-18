"""E8: run the full pipeline on the given clips and record processing speed per stage on this machine."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import alert_config, load_violence
from src.actions.evidence import save_evidence
from src.app.pipeline import analyse
from src.experts.suspicious import SuspiciousExpert
from src.person.fall_classifier import load_fall_model
from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector
from src.xai.render import render


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--demo_dir", default="outputs/demos")
    ap.add_argument("--out", default="outputs/results/speed.json")
    a = ap.parse_args()
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    detector = yolo_pose_detector("weights/yolov8n-pose.pt", device)
    rows = []
    for v in map(Path, a.videos):
        t0 = time.time()
        tracked = track_video(v, detector, deepsort_tracker())
        t1 = time.time()
        violence = load_violence(v, device=device)
        result = analyse(tracked, violence, alert_cfg=alert_config(), fall_model=load_fall_model(),
                         suspicious=SuspiciousExpert(v, tracked, device=device))
        t2 = time.time()
        out = Path(a.demo_dir) / f"{v.parent.name}_{v.stem}"
        out.mkdir(parents=True, exist_ok=True)
        render(v, tracked, result, out / "annotated.mp4")
        save_evidence(v, tracked, result, out / "evidence", getattr(violence, "heat", None))
        (out / "alerts.json").write_text(json.dumps({"data_source": str(v), **result}, indent=2))
        n = tracked["num_frames"]
        rows.append({"clip": f"{v.parent.name}/{v.name}", "frames": n, "video_fps": tracked["fps"], "track_fps": n / (t1 - t0),
                     "scoring_seconds_incl_model_load": t2 - t1, "end_to_end_fps": n / (time.time() - t0),
                     "size": [tracked["width"], tracked["height"]],
                     "windows": [(w["level"], round(w["p_abnormal"], 2), w["scored_by"], w["why"])
                                 for w in result["windows"]]})
        print(json.dumps(rows[-1]))
    Path(a.out).write_text(json.dumps({"data_source": "local demo clips (tuning / validation)",
                                       "machine": f"{platform.machine()} {device}", "clips": rows}, indent=2))


if __name__ == "__main__":
    main()

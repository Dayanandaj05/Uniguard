"""Write one tracks JSON (boxes, IDs, COCO-17 keypoints) per clip.

Examples:
    python scripts/run_frontend.py --manifest cache/distress/clips/manifest.csv --split tuning \
        --out cache/distress_keypoints/tuning
    python scripts/run_frontend.py --video my.mp4 --out cache/tracks
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector


def select_clips(manifest: Path, split: str, frozen: bool) -> list[dict[str, str]]:
    """Manifest rows of one split. The held-out test split needs an explicit freeze flag."""
    if split == "test" and not frozen:
        raise SystemExit("Refusing to process the test split without --thresholds_frozen.")
    with open(manifest, newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video")
    ap.add_argument("--manifest")
    ap.add_argument("--split", choices=["tuning", "test"], default="tuning")
    ap.add_argument("--thresholds_frozen", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="weights/yolov8n-pose.pt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if bool(a.video) == bool(a.manifest):
        raise SystemExit("Give exactly one of --video or --manifest.")
    if a.video:
        jobs = [(Path(a.video), {})]
    else:
        rows = select_clips(Path(a.manifest), a.split, a.thresholds_frozen)
        rows = rows[: a.limit] if a.limit else rows
        jobs = [(Path(a.manifest).parent / r["clip"],
                 {"label": int(r["label"]), "category": r["category"], "source": r["source"]}) for r in rows]

    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    detector = yolo_pose_detector(a.weights, device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, (path, meta) in enumerate(jobs, 1):
        dst = out / f"{path.stem}.json"
        if not dst.exists():
            result = track_video(path, detector, deepsort_tracker())
            dst.write_text(json.dumps(to_json(result, path=str(path), **meta)))
            print(f"[{i}/{len(jobs)}] {path.name}: {result['num_frames']} frames, "
                  f"{len(result['tracks'])} tracks", flush=True)


if __name__ == "__main__":
    main()

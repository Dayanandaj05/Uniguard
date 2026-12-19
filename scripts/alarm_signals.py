"""Run the models once per clip and save tracks and scores, so alert settings can be compared offline.

tuning: the distress TUNING clips. rwfval: our RWF-2000 validation clips (`--root` = folder from
scripts/pack_rwf_val_clips.py; label 1 = Fight). The official val folder (our test set) is never used.
tuning (as before): the distress TUNING clips. meva: the normal-activity footage already tracked in
cache/normal/tracks (tracks are reused; the violence and person scores are recomputed).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from false_alarms import window_frames
from preprocess_rwf import motion_energy
from src.experts.suspicious import SuspiciousExpert
from src.features.windows import sample_indices, window_bounds
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector
from src.models.cata import load_cata, score


class Seeking(SuspiciousExpert):
    """Reads only the frames it needs: the normal footage is five minutes of 1080p per clip."""

    def _frames(self, picks: list[int]) -> list[np.ndarray]:
        return [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in window_frames(Path(self.video), picks)]


def signals(video: Path, tracked: dict, model, expert: Seeking) -> dict:
    """Per window: violence score and each person's (class, P(not normal))."""
    violence, people = [], []
    for s, e in window_bounds(tracked["num_frames"], tracked["fps"]):
        rgb = np.stack([cv2.resize(f, (224, 224))
                        for f in window_frames(video, [s + int(j) for j in sample_indices(e - s)])])
        violence.append(score(model, rgb, motion_energy(rgb))[0])
        people.append({tid: [r["class"], r["p"]] for tid, r in expert(s, e).items()})
    return {"cata": violence, "people": people}


def meva_video(name: str) -> Path:
    """The footage for a saved track file; one video was stored under its camera id alone."""
    path = Path("cache/normal/meva") / name
    if not path.is_file():
        path = path.with_name(name.split(".")[-2] + ".avi")
    if not path.is_file():
        raise FileNotFoundError(f"no MEVA video for {name}")
    return path


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("which", choices=["tuning", "meva", "rwfval"])
    ap.add_argument("--root", default="cache/rwf_val_clips", help="rwfval: folder that contains train/")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    a = ap.parse_args()
    out = Path("cache/alarms") / a.which
    out.mkdir(parents=True, exist_ok=True)
    model, backbone = load_cata("weights/cata_rwf.pt"), None
    if a.which == "rwfval":
        with open(a.split_csv, newline="") as fh:
            jobs = [(Path(a.root) / r["path"], None, int(r["label"])) for r in csv.DictReader(fh)
                    if r["split"] == "val" and r["path"].startswith("train/")]
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        detector = yolo_pose_detector("weights/yolov8n-pose.pt", device)
    elif a.which == "tuning":
        with open("cache/distress/clips/manifest.csv", newline="") as fh:
            jobs = [(Path("cache/distress/clips") / r["clip"], None, int(r["label"]))
                    for r in csv.DictReader(fh) if r["split"] == "tuning"]
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        detector = yolo_pose_detector("weights/yolov8n-pose.pt", device)
    else:
        jobs = [(meva_video(json.loads(f.read_text())["path"]), f, 0)
                for f in sorted(Path("cache/normal/tracks").glob("*.json"))]
    for n, (video, saved, label) in enumerate(jobs):
        name = f"{video.parent.name}_{video.stem}" if a.which == "rwfval" else (saved or video).stem  # Fight/NonFight share stems
        target = out / f"{name}.json"
        if target.is_file():
            continue
        if saved is None:
            tracked = track_video(video, detector, deepsort_tracker())
        else:
            tracked = json.loads(saved.read_text())
        expert = Seeking(video, tracked, backbone=backbone)
        backbone = expert.backbone
        extra = signals(video, tracked, model, expert)
        base = json.loads(saved.read_text()) if saved else to_json(tracked)
        target.write_text(json.dumps(base | extra | {"label": label}))
        print(n + 1, len(jobs), video.stem, flush=True)


if __name__ == "__main__":
    main()

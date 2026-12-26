"""LOCKED fall set HARE (Zenodo 24432867, CC BY 4.0): run once, after docs/build/PREREG_FINAL.md (Kaggle GPU).

    python scripts/mission_hare.py --out DIR [--shard 0/2] [--hours 8.5]

Per clip, exactly as the app does it: pose detection and tracking on every frame, then 5 s windows. Saves the fall
classifier's inputs (scored later with the frozen classifier, which is not in git) and the video model's probability.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.windows import window_bounds  # noqa: E402
from src.person.fall_classifier import track_features  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

RECORD = "https://zenodo.org/api/records/24432867/files/{}/content"


def video_model(work: Path):
    """The optional fall video model, from the attached output of the training job."""
    from src.experts.fall_videomae import VideoFall

    found = next((p for p in Path("/kaggle/input").rglob("final_full/config.json")), None)
    if found is None:
        with zipfile.ZipFile(next(Path("/kaggle/input").rglob("out.zip"))) as z:
            z.extractall(work, [m for m in z.namelist() if m.startswith(("final_full/", "final_crop/"))])
        found = work / "final_full" / "config.json"
    return VideoFall(found.parents[1] / "final_full", found.parents[1] / "final_crop", "cuda")


def score_clip(path: Path, detector, video, cfg) -> tuple[float, list]:
    """(highest video-model probability, fall-classifier inputs of every person and window), as the app does it."""
    from src.frontend.tracks import deepsort_tracker, to_json, track_video

    tracked = to_json(track_video(path, detector, deepsort_tracker()))
    cap, frames = cv2.VideoCapture(str(path)), []
    while (got := cap.read())[0]:
        f = got[1]
        scale = min(1.0, 960 / max(f.shape[:2]))  # the video model shrinks to 960 itself
        frames.append(cv2.resize(f, (round(f.shape[1] * scale), round(f.shape[0] * scale)),
                                 interpolation=cv2.INTER_AREA) if scale < 1 else f)
    cap.release()
    wide = tracked["width"] / frames[0].shape[1] if "width" in tracked else 1.0
    probs, rows = [], []
    for s, e in window_bounds(len(frames), float(tracked["fps"])):
        boxes = np.array([b for t in tracked["boxes"] for b in t[s:e] if b is not None]).reshape(-1, 4)
        probs.append(video(frames[s:e], boxes / wide))
        rows += [x.tolist() for t in tracked["tracks"]
                 if (x := track_features(np.asarray(t)[s:e], float(tracked["fps"]), cfg)) is not None]
    return max(probs, default=0.0), rows


def pose_weights() -> None:
    """Fetch the detector the app ships with and refuse any other file (hash frozen in PREREG_FINAL.md)."""
    import hashlib

    from ultralytics import YOLO

    YOLO("yolov8n-pose.pt")
    found = hashlib.sha256(Path("yolov8n-pose.pt").read_bytes()).hexdigest()
    if not found.startswith("c6fa93dd1ee4a2c1"):
        sys.exit(f"pose weights differ from the frozen ones: {found}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shard", help="k/n: every n-th clip from the k-th (default: one process per GPU)")
    ap.add_argument("--hours", type=float, default=8.5)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    work = Path("/kaggle/temp/hare")
    work.mkdir(parents=True, exist_ok=True)
    import torch

    if a.shard is None:  # fetch once, then one process per GPU
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "deep-sort-realtime", "ultralytics",
                        "transformers"], check=True)
        pose_weights()
        for name in ("HARE_DAY.zip", "HARE_NIGHT.zip"):
            subprocess.run(["curl", "-sSfL", "--retry", "10", "--retry-all-errors", "-C", "-", "-o",
                            str(work / name), RECORD.format(name)], check=True)
        gpus = max(torch.cuda.device_count(), 1)
        running = [subprocess.Popen([sys.executable, __file__, "--out", str(a.out), "--shard", f"{k}/{gpus}",
                                     "--hours", str(a.hours)], env={**__import__("os").environ,
                                     "CUDA_VISIBLE_DEVICES": str(k)}) for k in range(gpus)]
        codes = [p.wait() for p in running]
        print("shards finished", codes, flush=True)
        sys.exit(0 if not any(codes) else 1)

    from src.frontend.tracks import yolo_pose_detector

    video = video_model(work / f"models{a.shard[0]}")
    detector = yolo_pose_detector("yolov8n-pose.pt", "cuda")
    cfg = load_pose_rules_config()
    k, n = (int(v) for v in a.shard.split("/"))
    archives = [zipfile.ZipFile(work / name) for name in ("HARE_DAY.zip", "HARE_NIGHT.zip")]
    members = sorted((m, i) for i, z in enumerate(archives) for m in z.namelist()
                     if m.lower().endswith((".mp4", ".mov")) and "__MACOSX" not in m)
    # a seeded shuffle: a run cut short by the time limit is then still a fair sample of every class
    order = np.random.default_rng(42).permutation(len(members))[k::n]
    began, feats, failed = time.time(), {}, []
    with (a.out / f"hare_{k}.jsonl").open("w") as fh:
        for count, j in enumerate(order):
            if time.time() - began > a.hours * 3600:
                break
            member, i = members[j]
            path = work / f"clip{k}{Path(member).suffix.lower()}"
            path.write_bytes(archives[i].read(member))
            try:
                best, rows = score_clip(path, detector, video, cfg)
                fh.write(json.dumps({"clip": member, "video": best, "features": rows}) + "\n")
                fh.flush()
            except Exception as err:  # one unreadable clip must not lose the run
                failed.append(f"{member}: {type(err).__name__}: {err}")
            if count % 100 == 0:
                print(k, count, "of", len(order), f"{time.time() - began:.0f}s", "failed", len(failed), flush=True)
    (a.out / f"hare_{k}_done.json").write_text(json.dumps(
        {"data_source": "HARE, Zenodo 24432867 (locked)", "planned": int(len(order)), "failed": failed}))


if __name__ == "__main__":
    main()

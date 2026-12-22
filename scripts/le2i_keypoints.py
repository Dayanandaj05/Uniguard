"""Keypoints for Le2i fall videos (more training scenes for the fall classifier; meant for Kaggle).

Le2i (Charfi et al., 2013; CC BY-NC-SA 3.0, academic use): 320x240 videos from four scenes (coffee room, home,
lecture room, office); fall videos have an annotation file whose first two lines are the first and last frame of
the fall. Kaggle mirror attached as dataset `tuyenldvn/falldataset-imvia` (provenance not verified by us).
Each video becomes one clip: for a fall, from 2 s before the first fall frame to 3 s after the last; for a video
without a fall, a 10 s segment from the middle. Extracts keypoints only; no rule or model is evaluated here.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.frontend.tracks import deepsort_tracker, to_json, track_video, yolo_pose_detector

SCENES = ("coffee", "home", "lecture", "office")


def scene_of(path: Path) -> str:
    """Scene name from any part of the path (Le2i folders are named like 'Coffee_room_01', 'Home_02')."""
    for part in (p.lower() for p in path.parts):
        for s in SCENES:
            if s in part:
                return s
    return "unknown"


def fall_span(annotation: Path | None) -> tuple[int, int] | None:
    """(first, last) fall frame from an annotation file, or None when it marks no fall."""
    if annotation is None or not annotation.is_file():
        return None
    nums = re.findall(r"-?\d+", "\n".join(annotation.read_text(errors="ignore").splitlines()[:2]))
    if len(nums) < 2:
        return None
    a, b = int(nums[0]), int(nums[1])
    return (a, b) if a > 0 and b >= a else None


def find_annotation(video: Path, annotations: dict[str, Path]) -> Path | None:
    """The annotation file for a video: same stem, preferring the same scene folder."""
    return annotations.get(f"{scene_of(video)}/{video.stem.lower()}") or annotations.get(video.stem.lower())


def strip_audio(video: Path, out: Path) -> Path:
    """Re-encode without the audio stream: OpenCV's decoder crashes (SIGSEGV) on Le2i's broken mp3 track."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-an", "-c:v", "libx264",
                    "-preset", "ultrafast", str(out)], check=True)
    return out


def cut(video: Path, first: int, last: int, out: Path) -> tuple[Path, float]:
    """Write frames first..last of `video` to `out`; returns (out, fps)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(first, 0))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(max(last - first + 1, 1)):
        ok, f = cap.read()
        if not ok:
            break
        writer.write(f)
    writer.release()
    cap.release()
    return out, fps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="/kaggle/input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="yolov8n-pose.pt")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO

    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".avi", ".mp4"})
    annotations: dict[str, Path] = {}
    for p in root.rglob("*.txt"):
        annotations.setdefault(f"{scene_of(p)}/{p.stem.lower()}", p)
        annotations.setdefault(p.stem.lower(), p)
    print(len(videos), "videos,", len(annotations) // 2, "annotation files; first:", [str(v.relative_to(root)) for v in videos[:3]], flush=True)
    assert videos, "no videos found: is the dataset attached?"
    if a.limit:
        videos = videos[::max(len(videos) // a.limit, 1)][:a.limit]
    YOLO(a.weights)
    detector = yolo_pose_detector(a.weights, "cuda" if torch.cuda.is_available() else "cpu")
    tmp = Path("/kaggle/temp/le2i")
    tmp.mkdir(parents=True, exist_ok=True)
    counts = {"fall": 0, "no_fall": 0, "failed": 0}
    for i, video in enumerate(videos):
        try:
            plain = strip_audio(video, tmp / "plain.mp4")
            cap = cv2.VideoCapture(str(plain))
            n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()
            ann = find_annotation(video, annotations)
            span = fall_span(ann)
            status = "fall_span" if span else "marked_no_fall" if ann is not None else "no_annotation_file"
            if span:
                first, last, label = max(span[0] - int(2 * fps), 0), min(span[1] + int(3 * fps), n - 1), 1
            else:
                mid = n // 2
                first, last, label = max(mid - int(5 * fps), 0), min(mid + int(5 * fps), n - 1), 0
            clip, _ = cut(plain, first, last, tmp / "seg.mp4")
            result = track_video(clip, detector, deepsort_tracker())
            scene = scene_of(video)
            (out / f"le2i_{i:03d}.json").write_text(json.dumps(to_json(
                result, path=str(video.relative_to(root)), label=label, source="le2i", subject=scene,
                fall_frames=list(span) if span else None, annotation_status=status)))
            counts[status] = counts.get(status, 0) + 1
            counts["fall" if label else "no_fall"] += 1
        except Exception as exc:  # one unreadable video must not lose the run
            counts["failed"] += 1
            print("failed", video.name, repr(exc), flush=True)
        if i % 20 == 0:
            print(i, counts, flush=True)
    print("done", counts, flush=True)


if __name__ == "__main__":
    main()

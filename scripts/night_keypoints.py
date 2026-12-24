"""Pose keypoints for footage this project has not used before (meant for Kaggle GPU, internet on).

    python scripts/night_keypoints.py SOURCE --out DIR [--limit N]

SOURCE
  oops        OmniFall "OOPS-Fall": genuine accidents (CC BY-NC-SA 4.0). LOCKED: scored once, after every choice.
  mcfd        Multiple Cameras Fall Dataset (Auvinet et al., Universite de Montreal): a room with 8 cameras. Training.
  ofsyn       OmniFall synthetic videos (CC BY-NC 4.0). SYNTHETIC, training only, never a test.
  meva-train  MEVA normal footage (CC BY 4.0) from cameras used as fall negatives.
  meva-dev2   MEVA held-out footage for the false-alarm follow-up (experiment F2).
  meva-lock   MEVA cameras never used for anything. LOCKED: false alarms per hour, after every choice.

Extraction only: no model or rule is run here. One compressed .npz per video: tracks [N, T, 17, 3], fps, name.
Videos are tracked exactly as the app tracks them, except `ofsyn` (one actor per clip: most confident person).
"""
from __future__ import annotations

import argparse
import csv
import http.client
import io
import json
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector

HF = "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/"
OOPS_TAR = "https://huggingface.co/datasets/pengxiang/oops/resolve/main/video_and_anns.tar.gz"
MEVA = "https://mevadata-public-01.s3.amazonaws.com/"
MEVA_DAY = "drops-123-r13/2018-03-07/"
CAMERAS = {"meva-train": ("G328", "G336", "G339", "G424", "G300", "G341", "G301", "G331"),
           "meva-lock": ("G505", "G506", "G509", "G326", "G299", "G340"),
           "meva-dev2": ("G423", "G330", "G436", "G508")}
MEVA_PER_CAMERA = {"meva-train": 2, "meva-lock": 4, "meva-dev2": 4}
SYN_VIDEOS, SEED = 3000, 42


def curl(url: str, dest: Path) -> None:
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(dest), url], check=True)


def labels(name: str, work: Path) -> list[dict]:
    path = work / name.split("/")[-1]
    curl(HF + name, path)
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


class Resuming(io.RawIOBase):
    """A forward-only read of a large file that asks again from where it was when the connection drops."""

    def __init__(self, url: str, tries: int = 30) -> None:
        self.url, self.tries, self.pos = url, tries, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=120) as reply:
            self.size = int(reply.headers["Content-Length"])
        self.remote = None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        want = min(len(buffer), self.size - self.pos)
        if want <= 0:
            return 0
        for attempt in range(self.tries):
            try:
                if self.remote is None:
                    request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-"})
                    self.remote = urllib.request.urlopen(request, timeout=120)
                    if self.pos and self.remote.status != 206:
                        raise OSError(f"the server ignored the range request: {self.remote.status}")
                data = self.remote.read(want)
                if data:
                    buffer[:len(data)] = data
                    self.pos += len(data)
                    return len(data)
                raise OSError("connection closed early")
            except (OSError, http.client.HTTPException) as err:
                print(f"download interrupted at {self.pos / 1e9:.1f} GB ({err}); try {attempt + 1}", flush=True)
                self.remote = None
                time.sleep(min(60, 5 * (attempt + 1)))
        raise OSError(f"download failed at byte {self.pos}")


def oops_videos(work: Path) -> Iterator[tuple[str, Path]]:
    """Stream the 48 GB archive (a tar holding video.tar.gz) and keep only the 818 videos OmniFall lists."""
    wanted = {r["oops_path"]: r["itw_path"] for r in labels("data_files/oops_video_mapping.csv", work)}
    with tarfile.open(fileobj=io.BufferedReader(Resuming(OOPS_TAR), 1 << 22), mode="r|gz") as outer:
        for member in outer:
            if not member.name.endswith("video.tar.gz"):
                continue
            with tarfile.open(fileobj=outer.extractfile(member), mode="r|gz") as inner:
                for video in inner:
                    name = video.name.removeprefix("./")
                    target = wanted.pop(name, None)
                    if target is None:
                        continue
                    path = work / "clip.mp4"
                    path.write_bytes(inner.extractfile(video).read())
                    yield target.removesuffix(".mp4"), path
                    if not wanted:
                        return
    print(f"{len(wanted)} listed videos were not in the archive", flush=True)


def mcfd_videos(work: Path) -> Iterator[tuple[str, Path]]:
    files = sorted(Path("/kaggle/input").rglob("chute*/cam*.avi"))
    for f in files:
        yield f"{f.parent.name}/{f.stem}", f


def syn_videos(work: Path) -> Iterator[tuple[str, Path]]:
    """A fixed sample of synthetic clips: every clip with a fall, filled up with everyday movements."""
    rows = labels("labels/of-syn.csv", work)
    falls = sorted({r["path"] for r in rows if r["label"] in ("1", "2")})
    others = sorted({r["path"] for r in rows} - set(falls))
    rng = np.random.default_rng(SEED)
    n_fall = min(len(falls), SYN_VIDEOS // 2)
    chosen = {*rng.choice(falls, n_fall, replace=False), *rng.choice(others, SYN_VIDEOS - n_fall, replace=False)}
    archive = work / "syn.tar"
    curl(HF + "data_files/omnifall-synthetic_av1.tar", archive)
    with tarfile.open(archive) as tar:
        for member in tar:
            name = member.name.removeprefix("./").removesuffix(".mp4")
            key = next((k for k in (name, "/".join(name.split("/")[-2:])) if k in chosen), None)
            if key is None:
                continue
            raw = work / "raw.mp4"
            raw.write_bytes(tar.extractfile(member).read())
            path = work / "clip.mp4"  # OpenCV cannot always read AV1
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-preset", "ultrafast",
                            "-crf", "18", "-an", str(path)], check=True)
            yield key, path


def meva_videos(work: Path, source: str) -> Iterator[tuple[str, Path]]:
    keys: list[str] = []
    for hour in ("11", "13", "14", "16", "17"):
        url = f"{MEVA}?list-type=2&max-keys=1000&prefix={MEVA_DAY}{hour}/"
        with urllib.request.urlopen(url) as reply:
            text = reply.read().decode()
        for block in text.split("<Contents>")[1:]:
            key = block.split("<Key>")[1].split("</Key>")[0]
            if key.endswith(".r13.avi") and int(block.split("<Size>")[1].split("</Size>")[0]) > 20_000_000:
                keys.append(key)
    for camera in CAMERAS[source]:
        for key in sorted(k for k in keys if f".{camera}." in k)[:MEVA_PER_CAMERA[source]]:
            path = work / "clip.avi"
            curl(MEVA + key, path)
            yield Path(key).name.removesuffix(".r13.avi"), path


def main_person(path: Path, model, device: str) -> tuple[np.ndarray, float]:
    """Keypoints [1, T, 17, 3] of the most confident person in each frame, in batches."""
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    out = np.zeros((len(frames), 17, 3), dtype=np.float32)
    for start in range(0, len(frames), 32):
        for i, r in enumerate(model.predict(frames[start:start + 32], conf=0.25, device=device, verbose=False)):
            if r.boxes is not None and len(r.boxes):
                out[start + i] = r.keypoints.data[int(r.boxes.conf.argmax())].cpu().numpy()
    return out[None], fps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["oops", "mcfd", "ofsyn", "meva-train", "meva-lock", "meva-dev2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out, work = Path(a.out), Path("/kaggle/temp/work")
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    import torch
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO("yolov8n-pose.pt")  # downloads the same weights the app ships with
    detector = yolo_pose_detector("yolov8n-pose.pt", device)
    videos = (oops_videos(work) if a.source == "oops" else mcfd_videos(work) if a.source == "mcfd"
              else syn_videos(work) if a.source == "ofsyn" else meva_videos(work, a.source))
    done, failed = [], []
    for name, path in videos:
        try:
            if a.source == "ofsyn":
                tracks, fps = main_person(path, model, device)
            else:
                result = track_video(path, detector, deepsort_tracker())
                shape = (0, result["num_frames"], 17, 3)
                tracks = np.stack(result["tracks"]) if result["tracks"] else np.zeros(shape, dtype=np.float32)
                fps = result["fps"]
        except ValueError as err:  # a video with no decodable frame
            failed.append(f"{name}: {err}")
            continue
        np.savez_compressed(out / f"{len(done):05d}.npz", tracks=tracks.astype(np.float16), fps=fps, name=name)
        done.append(name)
        if len(done) % 50 == 0 or a.source.startswith("meva"):
            print(len(done), name, flush=True)
        if a.limit and len(done) >= a.limit:
            break
    (out / "index.json").write_text(json.dumps({"source": a.source, "videos": done, "failed": failed}, indent=1))
    print(f"{len(done)} videos, {len(failed)} failed", flush=True)
    if not done:
        sys.exit("no video was processed")


if __name__ == "__main__":
    main()

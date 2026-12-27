"""Body points, boxes and in-box movement of the distress sprint's sets, on this Mac. docs/build/DISTRESS_LOCKED.md

    python scripts/distress_keypoints.py fetch tune|locked
    python scripts/distress_keypoints.py run tune|locked        # resumes; one GPU job at a time

The app's own detector and tracker run on every frame. Output: cache/distress_sprint/<part>/<set>/<clip>.npz.
Nothing under `locked` is opened before docs/build/PREREG_DISTRESS.md is committed.
"""
from __future__ import annotations

import random
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.person.stillness import PictureMemory, changed_share  # noqa: E402

WORK = ROOT / "cache/distress_sprint"
TUNE_PEOPLE = (1, 3, 4, 5, 7, 8, 12, 13, 14, 15)
LOCK_PEOPLE = (16, 17, 18, 19, 20, 23, 26, 27, 30, 32)
TUNE_CAMERAS, LOCK_CAMERAS = ("Cam04", "Cam06", "PTZ04"), ("Cam05", "PTZ06")
MCAD = "https://zenodo.org/api/records/884592/files/ID{:04d}.mp4.tar.gz/content"
KTH = "https://www.csc.kth.se/cvap/actions/{}.zip"
HUMOLS = "https://datashare.ed.ac.uk/bitstream/handle/10283/8851/{}.mp4"


def mcad_part(name: str) -> str | None:
    """'tune', 'locked' or None (not used) for a file such as ID0001_N_Cam06_A13_S03.mp4."""
    person, _, camera, _, take = Path(name).stem.split("_")
    n = int(person[2:])
    if take not in ("S01", "S02"):
        return None
    if n in TUNE_PEOPLE and camera in TUNE_CAMERAS:
        return "tune"
    return "locked" if n in LOCK_PEOPLE and camera in LOCK_CAMERAS else None


def download(url: str, to: Path) -> Path:
    if not to.is_file():
        part = to.with_suffix(to.suffix + ".part")
        subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-all-errors", "-o", str(part), url], check=True)
        part.rename(to)
    return to


def fetch_kth() -> None:
    """KTH waving, clapping, jogging, running: people 1 to 8 for tuning, 9 to 25 locked."""
    for part in ("tune", "locked"):
        (WORK / "raw" / part / "kth").mkdir(parents=True, exist_ok=True)
    for action in ("handwaving", "handclapping", "jogging", "running"):
        if list((WORK / "raw/locked/kth").glob(f"*{action}*.avi")):
            continue
        archive = download(KTH.format(action), WORK / "raw" / f"{action}.zip")
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.lower().endswith(".avi"):  # person01_handwaving_d1_uncomp.avi
                    part = "tune" if int(Path(name).name[6:8]) <= 8 else "locked"
                    (WORK / "raw" / part / "kth" / Path(name).name).write_bytes(z.read(name))
        archive.unlink()


def fetch(part: str) -> None:
    """Download and keep only the clips that belong to `part`."""
    raw = WORK / "raw" / part
    (raw / "mcad").mkdir(parents=True, exist_ok=True)

    def person(n: int) -> None:
        mark = raw / f"mcad_{n}.done"
        if mark.is_file():
            return
        archive = download(MCAD.format(n), raw / f"{n}.tgz")
        with tarfile.open(archive) as tar:
            for m in tar.getmembers():
                name = Path(m.name).name
                if m.isfile() and name.endswith(".mp4") and mcad_part(name) == part:
                    (raw / "mcad" / name).write_bytes(tar.extractfile(m).read())
        archive.unlink()
        mark.touch()
        print("mcad person", n, len(list((raw / "mcad").glob("*.mp4"))), "clips", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(person, TUNE_PEOPLE if part == "tune" else LOCK_PEOPLE))
    fetch_kth()
    if part == "locked":
        (raw / "humols").mkdir(exist_ok=True)
        for i in range(1, 102):
            download(HUMOLS.format(i), raw / "humols" / f"{i}.mp4")
    print("FETCHED", part, flush=True)


def first_minutes(path: Path, seconds: float = 120.0) -> Path:
    """HuMoLs videos run up to 11 minutes: a copy of the start, frames untouched."""
    to = WORK / "raw/humols_short" / path.name
    if not to.is_file():
        to.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-t", str(seconds), "-c", "copy", str(to)], check=True)
    return to


def extract(path: Path, detector, tracker) -> dict[str, np.ndarray]:
    """One clip: fps, size, and per track body points, boxes (nan: not seen) and movement inside the box."""
    from src.frontend.tracks import track_video

    t = track_video(path, detector, tracker)
    n = t["num_frames"]
    boxes = np.array([[b if b is not None else [np.nan] * 4 for b in track] for track in t["boxes"]],
                     np.float32).reshape(-1, n, 4)
    motion, memory = np.full(boxes.shape[:2], np.nan, np.float32), PictureMemory()
    cap = cv2.VideoCapture(str(path))
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        pair = memory.add(i / t["fps"], frame)
        for k in range(len(boxes)) if pair is not None else ():
            if np.isfinite(boxes[k, i]).all():
                share = changed_share(pair[0], pair[1], boxes[k, i], pair[2])
                motion[k, i] = np.nan if share is None else share
    cap.release()
    return {"fps": np.float32(t["fps"]), "size": np.array([t["width"], t["height"]]), "boxes": boxes, "motion": motion,
            "tracks": np.array(t["tracks"], np.float32).reshape(-1, n, 17, 3).astype(np.float16)}


def run(part: str) -> None:
    import torch

    from src.frontend.tracks import deepsort_tracker, yolo_pose_detector

    detector = yolo_pose_detector(ROOT / "weights/yolov8n-pose.pt", "mps" if torch.backends.mps.is_available() else "cpu")
    began, failed, frames, clips = time.time(), [], 0, []
    while True:  # clips may still be arriving: start with what is there and look again
        done = {p.stem for p in (WORK / part).glob("*/*.npz")} | {Path(f).stem for f in failed}
        clips = sorted(p for p in (WORK / "raw" / part).glob("*/*") if p.suffix in (".mp4", ".avi") and p.stem not in done
                       and (p.parent.name != "mcad" or (p.parents[1] / f"mcad_{int(p.name[2:6])}.done").is_file()))
        clips = [p for p in clips if p.parent.name != "mcad" or "_A02_" in p.name or p.name.endswith("_S01.mp4")]
        random.Random(42).shuffle(clips)  # a run cut short is then still a fair sample
        clips.sort(key=lambda p: "_A02_" not in p.name)  # waving first: there are fewest of them
        if not clips:
            if (WORK / f"fetch_{part}.log").is_file() and "FETCHED" in (WORK / f"fetch_{part}.log").read_text():
                break
            time.sleep(20)
            continue
        frames += batch(clips, part, detector, deepsort_tracker, failed, began)
    print("EXTRACTED", part, len(list((WORK / part).glob("*/*.npz"))), "clips,", len(failed), "failed", flush=True)


def batch(clips: list[Path], part: str, detector, new_tracker, failed: list[str], began: float) -> int:
    """Extract these clips; returns the number of frames."""
    frames = 0
    for count, path in enumerate(clips):
        to = WORK / part / path.parent.name / f"{path.stem}.npz"
        if to.is_file():
            continue
        to.parent.mkdir(parents=True, exist_ok=True)
        try:
            got = extract(first_minutes(path) if path.parent.name == "humols" else path, detector, new_tracker())
            np.savez_compressed(to.with_suffix(".tmp.npz"), **got)
            to.with_suffix(".tmp.npz").rename(to)
            frames += got["boxes"].shape[1]
        except Exception as err:  # one unreadable clip must not lose the run
            failed.append(path.name)
            print("FAILED", path.name, type(err).__name__, err, flush=True)
        if count % 50 == 0:
            print(count, len(clips), f"{time.time() - began:.0f} s, {frames} frames", flush=True)
    return frames


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("fetch", "run") or sys.argv[2] not in ("tune", "locked"):
        sys.exit(__doc__)
    {"fetch": fetch, "run": run}[sys.argv[1]](sys.argv[2])

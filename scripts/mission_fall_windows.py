"""Cut the fall TRAINING datasets into labelled 5 s windows for the video model (meant for a Kaggle CPU kernel).

    python scripts/mission_fall_windows.py --out DIR [--only urfd,gmdcsa] [--limit N]

For every window the app would judge, two views of its 16 frames are stored as JPEG:
  full  the whole picture;  crop  a wide square region around the people in the window.
Window labels come from the OmniFall segment annotations (URFD: its own per-frame posture file), with the rule of
experiment F1 (scripts/night_falls.py). No locked set (HARE, OOPS) and no tuning set (CAUCAFall, GMDCSA24 subjects
1 and 4) is ever downloaded or read here.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from night_falls import FALL, window_label  # noqa: E402  (the same labelling rule as F1)
from src.features.windows import sample_indices, window_bounds  # noqa: E402

HF = "https://huggingface.co/datasets/simplexsigil2/omnifall/resolve/main/"
URFD = "https://fenix.ur.edu.pl/~mkepski/ds/data/"
GMDCSA = "https://zenodo.org/api/records/13354453"
MEVA = "https://mevadata-public-01.s3.amazonaws.com/"
MEVA_CAMERAS = ("G328", "G336", "G339", "G424", "G300", "G341", "G301", "G331")  # training cameras only
MEVA_PER_CAMERA, SYN_VIDEOS, SEED = 4, 3000, 42
SIDE, SHARD, CROP_SCALE = 320, 400, 1.6  # stored long side; windows per file; how wide around the people

Marks = "list[tuple[str, float, float]] | None"
Video = "tuple[str, str, Path, list, float | None]"  # dataset, name, file, segment labels, forced frame rate


def curl(url: str, dest: Path) -> None:
    subprocess.run(["curl", "-sSfL", "--retry", "10", "--retry-all-errors", "-o", str(dest), url], check=True)


def omnifall(name: str, work: Path) -> dict[str, list[tuple[str, float, float]]]:
    path = work / f"{name.split('/')[-1]}"
    curl(HF + name, path)
    out: dict[str, list[tuple[str, float, float]]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["path"], []).append((r["label"], float(r["start"]), float(r["end"])))
    return out


def urfd(work: Path) -> Iterator:
    """70 sequences; the video holds depth (left) beside colour (right). Labels: -1 upright, 0 falling, 1 lying."""
    posture: dict[str, dict[int, int]] = {}
    for part in ("falls", "adls"):
        path = work / f"urfd_{part}.csv"
        curl(f"{URFD}urfall-cam0-{part}.csv", path)
        for row in csv.reader(path.open()):
            posture.setdefault(row[0], {})[int(row[1])] = int(row[2])
    for kind, count in (("fall", 30), ("adl", 40)):
        for n in range(1, count + 1):
            name = f"{kind}-{n:02d}"
            path = work / "urfd.mp4"
            curl(f"{URFD}{name}-cam0.mp4", path)
            frames = posture.get(name, {})
            marks = []
            if kind == "fall":  # one segment per posture: '1' = falling, '2' = on the floor
                for code, label in ((0, "1"), (1, "2")):
                    at = sorted(f for f, c in frames.items() if c == code)
                    if at:
                        marks.append((label, (at[0] - 1) / 30.0, at[-1] / 30.0))
            yield "urfd", name, path, marks, 30.0


def gmdcsa(work: Path) -> Iterator:
    """Subjects 2 and 3 only: 1 and 4 are kept for tuning."""
    marks = omnifall("labels/GMDCSA24.csv", work)
    with urllib.request.urlopen(GMDCSA, timeout=120) as reply:
        files = json.load(reply)["files"]
    archive = work / "gmdcsa.zip"
    curl(next(f["links"]["self"] for f in files if f["key"].endswith(".zip")), archive)
    with zipfile.ZipFile(archive) as z:
        for member in sorted(z.namelist()):
            m = re.search(r"Subject[ _]([23])/(ADL|Fall)/(\d+)\.mp4$", member)
            if not m:
                continue
            path = work / "gmdcsa.mp4"
            path.write_bytes(z.read(member))
            key = f"Subject_{m[1]}/{m[2]}/{m[3]}"
            if key in marks:
                yield "gmdcsa", key, path, marks[key], None


def le2i(work: Path) -> Iterator:
    marks = omnifall("labels/le2i.csv", work)
    for f in sorted(Path("/kaggle/input").rglob("*.avi")):
        scene = next((p for p in f.parts if p.startswith(("Coffee", "Home", "Office", "Lecture"))), None)
        number = re.search(r"\((\d+)\)", f.name)
        key = f"{scene}/video_{number[1]}" if scene and number else None
        if key in marks:
            silent = work / "le2i.avi"  # the broken MP3 track crashes OpenCV's decoder, so drop the audio
            if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-an", "-c:v", "copy", str(silent)]).returncode:
                continue
            yield "le2i", key, silent, marks[key], None


def mcfd(work: Path) -> Iterator:
    marks = omnifall("labels/mcfd.csv", work)
    for f in sorted(Path("/kaggle/input").rglob("chute*/cam*.avi")):
        key = f"{f.parent.name}/{f.stem}"
        if key in marks:
            yield "mcfd", key, f, marks[key], 30.0  # the header says 120 fps; the footage is 30


def ofsyn(work: Path) -> Iterator:
    """SYNTHETIC, training only: every clip with a fall, filled up with everyday movements."""
    marks = omnifall("labels/of-syn.csv", work)
    falls = sorted(k for k, v in marks.items() if any(label in ("1", "2") for label, _, _ in v))
    others = sorted(set(marks) - set(falls))
    rng = np.random.default_rng(SEED)
    n = min(len(falls), SYN_VIDEOS // 2)
    chosen = {*rng.choice(falls, n, replace=False), *rng.choice(others, SYN_VIDEOS - n, replace=False)}
    archive = work / "syn.tar"
    curl(HF + "data_files/omnifall-synthetic_av1.tar", archive)
    with tarfile.open(archive) as tar:
        for member in tar:
            name = member.name.removeprefix("./").removesuffix(".mp4")
            key = next((k for k in (name, "/".join(name.split("/")[-2:])) if k in chosen), None)
            if key is None:
                continue
            raw, path = work / "raw.mp4", work / "syn.mp4"
            raw.write_bytes(tar.extractfile(member).read())
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-preset",
                            "ultrafast", "-crf", "18", "-an", str(path)], check=True)
            yield "ofsyn", key, path, marks[key], None


def meva(work: Path) -> Iterator:
    """Ordinary surveillance footage from the training cameras: every window is 'normal'."""
    keys: list[str] = []
    for hour in ("11", "13", "14", "16", "17"):
        url = f"{MEVA}?list-type=2&max-keys=1000&prefix=drops-123-r13/2018-03-07/{hour}/"
        with urllib.request.urlopen(url, timeout=120) as reply:
            text = reply.read().decode()
        keys += [k for k, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", text, re.S)
                 if k.endswith(".r13.avi") and int(size) > 20_000_000]
    for camera in MEVA_CAMERAS:
        for key in sorted(k for k in keys if f".{camera}." in k)[:MEVA_PER_CAMERA]:
            path = work / "meva.avi"
            curl(MEVA + key, path)
            yield "meva", Path(key).name.removesuffix(".r13.avi"), path, [], None


SOURCES = {"urfd": urfd, "gmdcsa": gmdcsa, "le2i": le2i, "mcfd": mcfd, "ofsyn": ofsyn, "meva": meva}


def shrink(frame: np.ndarray, side: int) -> np.ndarray:
    scale = min(1.0, side / max(frame.shape[:2]))
    if scale == 1.0:
        return frame
    return cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
                      interpolation=cv2.INTER_AREA)


def read(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """The wanted frames (long side at most 960, so that a crop of a far person keeps some detail)."""
    cap, out, i = cv2.VideoCapture(str(path)), {}, 0
    last = max(wanted)
    while i <= last and cap.grab():
        if i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                out[i] = shrink(frame, 960)
        i += 1
    cap.release()
    return out


def count(path: Path) -> tuple[int, float]:
    cap, n = cv2.VideoCapture(str(path)), 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    while cap.grab():
        n += 1
    cap.release()
    return n, fps


def crop_box(frames: list[np.ndarray], detector) -> tuple[int, int, int, int] | None:
    """A square around everybody seen in the window, CROP_SCALE times their extent. None: nobody was found."""
    boxes = [r.boxes.xyxy.cpu().numpy() for r in detector.predict(frames[1::3], classes=[0], conf=0.25,
                                                                  verbose=False)]
    boxes = np.concatenate([b for b in boxes if len(b)] or [np.zeros((0, 4))])
    if not len(boxes):
        return None
    x0, y0, x1, y1 = *boxes[:, :2].min(0), *boxes[:, 2:].max(0)
    h, w = frames[0].shape[:2]
    half = max(x1 - x0, y1 - y0) * CROP_SCALE / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return max(0, int(cx - half)), max(0, int(cy - half)), min(w, int(cx + half)), min(h, int(cy + half))


def jpegs(frames: list[np.ndarray]) -> list[np.ndarray]:
    return [cv2.imencode(".jpg", shrink(f, SIDE), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].ravel() for f in frames]


class Shards:
    """Windows go to disk in small files: a lost connection then costs one file, not the whole run."""

    def __init__(self, out: Path) -> None:
        self.out, self.rows, self.blobs, self.n = out, [], [], 0

    def add(self, row: dict, full: list[np.ndarray], crop: list[np.ndarray]) -> None:
        self.rows.append(row)
        self.blobs.append(full + crop)
        if len(self.rows) >= SHARD:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        flat = [b for window in self.blobs for b in window]
        ends = np.cumsum([len(b) for b in flat])
        np.savez(self.out / f"shard_{self.n:04d}.npz", data=np.concatenate(flat), ends=ends,
                 rows=json.dumps(self.rows))
        self.n, self.rows, self.blobs = self.n + 1, [], []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=",".join(SOURCES))
    ap.add_argument("--limit", type=int, default=0, help="videos per source (a trial run)")
    a = ap.parse_args()
    from ultralytics import YOLO

    out, work = Path(a.out), Path("/kaggle/temp/work")
    out.mkdir(parents=True, exist_ok=True)
    names = a.only.split(",")
    if len(names) > 1:  # one process per source: a native decoder crash then loses that source only
        codes = {n: subprocess.run([sys.executable, __file__, "--out", str(out / n), "--only", n,
                                    "--limit", str(a.limit)]).returncode for n in names}
        (out / "report.json").write_text(json.dumps({"exit_codes": codes}, indent=1))
        print(codes, flush=True)
        sys.exit(0 if any(c == 0 for c in codes.values()) else 1)
    work.mkdir(parents=True, exist_ok=True)
    detector = YOLO("yolov8n.pt")
    shards, report, rng = Shards(out), {}, np.random.default_rng(SEED)
    for source in a.only.split(","):
        done = report[source] = {"videos": 0, "fall": 0, "normal": 0, "left_out": 0, "failed": []}
        try:
            for dataset, name, path, marks, forced in SOURCES[source](work):
                frames_n, fps = count(path)
                if not frames_n:
                    done["failed"].append(f"{name}: no frames")
                    continue
                fps = forced or fps
                windows = []
                for start, end in window_bounds(frames_n, fps):
                    label = window_label(marks, start / fps, end / fps)
                    if label is None:
                        done["left_out"] += 1
                        continue
                    picks = [start + int(i) for i in sample_indices(end - start)]
                    windows.append((start, label, picks))
                if not windows:
                    continue
                frames = read(path, {p for _, _, picks in windows for p in picks})
                for start, label, picks in windows:
                    clip = [frames[p] for p in picks if p in frames]
                    if len(clip) < 16:
                        continue
                    if source == "urfd":
                        clip = [f[:, f.shape[1] - f.shape[1] // 2:] for f in clip]
                    box = crop_box(clip, detector)
                    if box is None and label == 0 and rng.random() > 0.1:
                        continue  # empty scenes teach little: keep one in ten
                    view = clip if box is None else [f[box[1]:box[3], box[0]:box[2]] for f in clip]
                    shards.add({"dataset": dataset, "video": name, "start": start / fps, "label": label,
                                "person": box is not None}, jpegs(clip), jpegs(view))
                    done["fall" if label else "normal"] += 1
                done["videos"] += 1
                if done["videos"] % 100 == 0:
                    print(source, done["videos"], "videos", done["fall"], "fall", done["normal"], "normal", flush=True)
                if a.limit and done["videos"] >= a.limit:
                    break
        except Exception as err:  # one source that cannot be fetched must not lose the others
            done["failed"].append(f"{type(err).__name__}: {err}")
        print(source, json.dumps({k: v for k, v in done.items() if k != "failed"}), done["failed"][:3], flush=True)
        shards.flush()
        (out / "report.json").write_text(json.dumps(
            {"data_source": "fall training datasets (see docs/build/DATA_SOURCES.csv)", "sources": report}, indent=1))
    if not any(r["videos"] for r in report.values()):
        sys.exit("no video was processed")


if __name__ == "__main__":
    main()

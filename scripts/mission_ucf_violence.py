"""Does the violence model already catch assault, fighting and violent robbery? (mission S3, meant for Kaggle GPU)

    python scripts/mission_ucf_violence.py --out DIR

UCF-Crime TRAINING videos only (the test list is read just to exclude it). Each video is cut into the live engine's
5 s windows (at most 40, spread over it) and scored by every violence model found under /kaggle/input. Labels are per
video, so only "did any window pass the threshold" can be judged.
"""
from __future__ import annotations

import argparse
import csv
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ucf_features import ARCHIVES, BASE, fetch  # noqa: E402
from ucf_normal import ARCHIVE, RangeFile, http_range  # noqa: E402

SECONDS, MOST = 5.0, 40
CLASSES = ("Assault", "Fighting", "Robbery")


def windows(path: Path):
    """(start second, the window's sampled frames at full size) for up to MOST windows."""
    from src.experts.violence_videomae import window_indices

    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = int(round(SECONDS * fps))
    if n < size // 2:
        return
    starts = np.arange(0, max(n - size, 0) + 1, max(1, size // 2))
    if len(starts) > MOST:
        starts = starts[np.linspace(0, len(starts) - 1, MOST).round().astype(int)]
    index = [a + window_indices(min(size, n - a)) for a in starts]
    need, got, i = {int(j) for row in index for j in row}, {}, 0
    while i <= max(need) and cap.grab():
        if i in need:
            ok, frame = cap.retrieve()
            if ok:
                got[i] = frame
        i += 1
    cap.release()
    for a, row in zip(starts, index):
        frames = [got[int(j)] for j in row if int(j) in got]
        if frames:
            yield a / fps, (frames + [frames[-1]] * 16)[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/kaggle/temp/ucfv")
    ap.add_argument("--normals", type=int, default=0, help="score only this many NORMAL training videos instead")
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=True)
    import torch

    from src.experts.violence_videomae import VideoMAEScorer

    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    folders = {}
    for z in Path("/kaggle/input").rglob("out.zip"):
        target = work / z.parent.name
        zipfile.ZipFile(z).extractall(target)
    for root in (Path("/kaggle/input"), work):
        for weights in root.rglob("final.pt"):
            if (weights.parent / "cv.json").is_file():
                folders["new" if "nosmooth" in str(weights) else "old"] = weights.parent
    print("models", {k: str(v) for k, v in folders.items()}, flush=True)
    if "new" not in folders:
        sys.exit("the retrained model is not attached")
    scorers = {k: VideoMAEScorer(v, "cuda" if torch.cuda.is_available() else "cpu") for k, v in folders.items()}
    lists = {}
    for name in ("Anomaly_Train.txt", "Anomaly_Test.txt"):
        fetch(BASE + "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/" + name, work / name)
        lists[name] = (work / name).read_text().split()
    test = {Path(line).name for line in lists["Anomaly_Test.txt"]}
    wanted = {Path(line).name: line.split("/")[0] for line in lists["Anomaly_Train.txt"]
              if line.split("/")[0] in CLASSES and Path(line).name not in test}
    done: set[str] = set()
    with (out / "ucf_violence.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video", "class", "start", *sorted(scorers)])
        for archive in [ARCHIVE] if a.normals else [a_ for a_ in ARCHIVES if a_.startswith("Anomaly")]:
            normal = bool(a.normals)
            with urllib.request.urlopen(urllib.request.Request(BASE + archive, method="HEAD"), timeout=120) as r:
                size = int(r.headers["Content-Length"])
            z = zipfile.ZipFile(io.BufferedReader(RangeFile(http_range(BASE + archive), size), 8 << 20))
            members = z.infolist()
            if normal:  # evenly over the archive, so that not only one camera is seen
                videos = [m for m in members if m.filename.endswith(".mp4") and Path(m.filename).name not in test
                          and m.file_size < 300e6]
                members = [videos[int(i)] for i in np.linspace(0, len(videos) - 1, min(a.normals, len(videos)))]
            for member in members:
                name = Path(member.filename).name
                cls = "Normal" if normal else wanted.get(name)
                if cls is None or name in done:
                    continue
                path = work / name
                with z.open(member) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 8 << 20)
                for start, frames in windows(path):
                    writer.writerow([name, cls, round(float(start), 2),
                                     *[round(scorers[k](frames)[0], 6) for k in sorted(scorers)]])
                path.unlink()
                done.add(name)
                fh.flush()
                if len(done) % 20 == 0:
                    print(len(done), archive, flush=True)
    print(f"{len(done)} videos; wanted and not found: {len(set(wanted) - done)}", flush=True)


if __name__ == "__main__":
    main()

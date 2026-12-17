"""Paper 3 features: YOLOv8 people -> per-person crop sequences -> MobileNetV2 features (Kaggle GPU).

UCF-Crime subset (authors' anomaly lists; mirror jinmang2/ucf_crime, research use, not
redistributed). Per video: 8 clips spread over its length, up to 3 people per clip. Linking inside a
3 s clip is greedy IoU (DeepSORT is used in the live pipeline).
"""
from __future__ import annotations

import argparse
import io
import random
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.experts.person_clips import CROPS, STEP_SECONDS, crops, link
from ucf_features import ARCHIVES, BASE, CLASSES, fetch, wanted
from ucf_normal import ARCHIVE, RangeFile, http_range

CLIPS, PEOPLE, DIM = 8, 3, 1280


def read_clips(path: Path) -> list[list[np.ndarray]]:
    """Up to 8 clips of 16 frames, 0.2 s apart, spread evenly over the video."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30.0) * STEP_SECONDS))
    if n < CROPS:
        cap.release()
        return []
    span = step * (CROPS - 1) + 1
    starts = sorted(set(np.linspace(0, max(0, n - span), CLIPS).astype(int).tolist()))
    need = [[min(n - 1, s + k * step) for k in range(CROPS)] for s in starts]
    wanted_frames, got, i = {f for c in need for f in c}, {}, 0
    while i <= max(wanted_frames):
        if not cap.grab():
            break
        if i in wanted_frames:
            ok, f = cap.retrieve()
            if ok:
                got[i] = f
        i += 1
    cap.release()
    return [[got[f] for f in c] for c in need if all(f in got for f in c)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="/kaggle/temp/ucfp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--normal_train", type=int, default=200)
    a = ap.parse_args()
    import torch
    import torchvision
    from ultralytics import YOLO

    from preprocess_rwf import embed

    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
    backbone = torchvision.models.mobilenet_v2(weights=weights).features.eval().to(device)
    detector = YOLO("yolov8n.pt")
    rows: list[tuple] = []

    def process(path: Path, split: str, label: int) -> None:
        feats = np.zeros((CLIPS, PEOPLE, CROPS, DIM), np.float16)
        mask = np.zeros((CLIPS, PEOPLE), bool)
        for c, frames in enumerate(read_clips(path)):
            res = detector.predict(frames, classes=[0], conf=0.25, device=device, verbose=False)
            boxes = [r.boxes.xyxy.cpu().numpy().tolist() for r in res]
            for p, track in enumerate(link(boxes, keep=PEOPLE)):
                feats[c, p] = embed(backbone, crops(frames, track), device)
                mask[c, p] = True
        rows.append((path.name, split, label, feats, mask))
        if len(rows) % 25 == 0:
            print(len(rows), flush=True)

    lists = []
    for name in ("Anomaly_Train.txt", "Anomaly_Test.txt"):
        fetch(BASE + "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/" + name, work / name)
        lists.append((work / name).read_text())
    todo = wanted(*lists)
    for archive in ARCHIVES:
        if archive.startswith("Normal_Videos_for"):
            continue  # those are all on the test list
        fetch(BASE + archive, work / archive)
        with zipfile.ZipFile(work / archive) as z:
            for member in z.namelist():
                name = Path(member).name
                if name in todo:
                    path = Path(z.extract(member, work / "x"))
                    process(path, todo[name][0], CLASSES.index(todo[name][1]))
                    path.unlink()
        (work / archive).unlink()

    listed = {Path(x).name for x in lists[0].split() if x.startswith("Training")}
    with urllib.request.urlopen(urllib.request.Request(BASE + ARCHIVE, method="HEAD"), timeout=120) as r:
        size = int(r.headers["Content-Length"])
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(http_range(BASE + ARCHIVE), size), 8 << 20))
    members = sorted((m for m in z.infolist() if Path(m.filename).name in listed and m.file_size < 300e6),
                     key=lambda m: m.filename)
    random.Random(42).shuffle(members)
    for m in members[: a.normal_train]:
        path = work / Path(m.filename).name
        with z.open(m) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8 << 20)
        process(path, "train", 0)
        path.unlink()
    np.savez_compressed(out / "ucf_person.npz", paths=np.array([r[0] for r in rows]),
                        split=np.array([r[1] for r in rows]), labels=np.array([r[2] for r in rows]),
                        feats=np.stack([r[3] for r in rows]), mask=np.stack([r[4] for r in rows]),
                        classes=np.array(CLASSES))
    print({s: {c: sum(r[1] == s and r[2] == i for r in rows) for i, c in enumerate(CLASSES)}
           for s in ("train", "test")}, flush=True)


if __name__ == "__main__":
    main()

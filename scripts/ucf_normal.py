"""Normal TRAINING videos for the UCF-Crime subset, read straight out of the 38 GB zip with HTTP ranges.

A seeded random sample of the authors' training-normal list (files over 300 MB skipped). Kaggle job.
"""
from __future__ import annotations

import argparse
import io
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ucf_features import BASE, CLASSES, SEGMENTS, FRAMES, read_frames

ARCHIVE = "Training-Normal-Videos-Part-1.zip"


def http_range(url: str) -> Callable[[int, int], bytes]:
    def get(start: int, end: int) -> bytes:
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    assert r.status == 206, r.status
                    return r.read()
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        raise AssertionError

    return get


class RangeFile(io.RawIOBase):
    """Read-only seekable file over a byte-range function, enough for zipfile."""

    def __init__(self, get: Callable[[int, int], bytes], size: int) -> None:
        self.get, self.size, self.pos = get, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = self.get(self.pos, self.pos + n - 1)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="/kaggle/temp/ucfn")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=200)
    a = ap.parse_args()
    import torch
    import torchvision

    from scripts.preprocess_rwf import embed

    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
    backbone = torchvision.models.mobilenet_v2(weights=weights).features.eval().to(device)
    with urllib.request.urlopen(BASE + "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/Anomaly_Train.txt") as r:
        listed = {Path(x).name for x in r.read().decode().split() if x.startswith("Training")}
    with urllib.request.urlopen(urllib.request.Request(BASE + ARCHIVE, method="HEAD"), timeout=120) as r:
        size = int(r.headers["Content-Length"])
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(http_range(BASE + ARCHIVE), size), 8 << 20))
    members = sorted((m for m in z.infolist() if Path(m.filename).name in listed and m.file_size < 300e6),
                     key=lambda m: m.filename)
    random.Random(42).shuffle(members)
    print("candidates", len(members), flush=True)
    rows, total = [], 0
    for m in members:
        if len(rows) >= a.count or total > 8e9:
            break
        path = work / Path(m.filename).name
        with z.open(m) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8 << 20)
        total += m.file_size
        seg = read_frames(path)
        path.unlink()
        if seg is None:
            continue
        flat = seg.reshape(-1, 224, 224, 3)
        feats = np.concatenate([embed(backbone, flat[i:i + 64], device) for i in range(0, len(flat), 64)])
        rows.append((path.name, feats.reshape(SEGMENTS, FRAMES, -1).astype(np.float32).mean(1).astype(np.float16)))
        if len(rows) % 25 == 0:
            print(len(rows), round(total / 1e9, 1), "GB", flush=True)
    n = len(rows)
    np.savez_compressed(out / "ucf_normal_train.npz", paths=np.array([r[0] for r in rows]),
                        split=np.array(["train"] * n), labels=np.zeros(n, dtype=int),
                        feats=np.stack([r[1] for r in rows]),
                        videomae=np.full((n, SEGMENTS), np.nan, np.float32), classes=np.array(CLASSES))
    print("normal training videos", n, "downloaded GB", round(total / 1e9, 2), flush=True)


if __name__ == "__main__":
    main()

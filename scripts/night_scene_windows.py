"""Scene-model features of real 5-second windows of UCF-Crime TRAINING videos (meant for Kaggle GPU).

    python scripts/night_scene_windows.py --out DIR

The videos are the per-person model's validation videos (docs/build/scene_val_videos.json), which the scene heads
score out-of-fold. Windows are cut as the live engine cuts them (5 s, 16 uniform frames), one after another, at most
240 per video spread over its length. No test video is in the list; no model is run beyond the two feature extractors.
"""
from __future__ import annotations

import argparse
import io
import json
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
sys.path.insert(0, str(Path(__file__).resolve().parent / "overnight"))
from ucf_extract import segment_features
from ucf_features import ARCHIVES, BASE, FRAMES, SEGMENTS
from ucf_normal import ARCHIVE, RangeFile, http_range

SECONDS, MOST = 5.0, 240
NAMES = Path(__file__).resolve().parents[1] / "docs/build/scene_val_videos.json"


def windows(path: Path, stride: float = SECONDS) -> "tuple[np.ndarray, np.ndarray, float] | None":
    """([N, 16, 224, 224, 3] RGB, start second of each window, hours of video)."""
    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = int(round(SECONDS * fps))
    if n < size // 2:
        return None
    starts = np.arange(0, max(n - size, 0) + 1, max(1, int(round(stride * fps))))
    if len(starts) > MOST:
        starts = starts[np.linspace(0, len(starts) - 1, MOST).round().astype(int)]
    index = np.stack([np.linspace(a, min(a + size, n) - 1, FRAMES).round() for a in starts]).astype(int)
    need, got, i, last = set(index.ravel().tolist()), {}, 0, None
    while i <= index.max() and cap.grab():
        if i in need:
            ok, frame = cap.retrieve()
            if ok:
                last = got[i] = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    if last is None:
        return None
    return np.stack([np.stack([got.get(int(j), last) for j in row]) for row in index]), starts / fps, n / fps / 3600


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/kaggle/temp/ucfwin")
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=True)
    import torch
    from transformers import CLIPVisionModelWithProjection, VideoMAEForVideoClassification

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vmae = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics").videomae
    vmae = vmae.half().eval().to(device)
    clip = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16").half().eval().to(device)
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    wanted, done, hours = set(json.loads(NAMES.read_text())), [], {}
    for archive in [*ARCHIVES, ARCHIVE]:
        if not wanted:
            break
        with urllib.request.urlopen(urllib.request.Request(BASE + archive, method="HEAD"), timeout=120) as r:
            size = int(r.headers["Content-Length"])
        z = zipfile.ZipFile(io.BufferedReader(RangeFile(http_range(BASE + archive), size), 8 << 20))
        for member in z.infolist():
            name = Path(member.filename).name
            if name not in wanted:
                continue
            path = work / name
            with z.open(member) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
            got = windows(path)
            path.unlink()
            if got is None:
                continue
            frames, starts, h = got
            v, c = [], []
            for i in range(0, len(frames), SEGMENTS):
                part = frames[i:i + SEGMENTS]
                k = len(part)
                part = np.concatenate([part, np.repeat(part[-1:], SEGMENTS - k, axis=0)])
                vf, cf = segment_features(part, vmae, clip, device)
                v.append(vf[:k])
                c.append(cf[:k])
            np.savez_compressed(out / f"{Path(name).stem}.npz", vmae=np.concatenate(v), clip=np.concatenate(c),
                                starts=starts, hours=h, name=name)
            wanted.discard(name)
            done.append(name)
            hours[name] = h
            print(len(done), archive, name, len(starts), flush=True)
    (out / "index.json").write_text(json.dumps({"videos": done, "missing": sorted(wanted)}, indent=1))
    print(f"{len(done)} videos, {len(wanted)} missing, {sum(hours.values()):.1f} h", flush=True)
    if not done:
        sys.exit("no video was processed")


if __name__ == "__main__":
    main()

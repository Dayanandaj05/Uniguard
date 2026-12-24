"""Stage 4: segment features of the UCF-Crime subset with VideoMAE-Base (Kinetics, not tuned on RWF) and CLIP.

Kaggle GPU. 32 segments per video, 16 frames each -> VideoMAE [32, 768], CLIP ViT-B/16 frames 0,4,8,12 averaged
[32, 512]. No labels are used here beyond naming the split and class. Saves after every archive.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ucf_features import ARCHIVES, BASE, CLASSES, SEGMENTS, fetch, read_frames, wanted  # noqa: E402


def segment_features(seg: np.ndarray, vmae, clip, device: str, progress=None) -> "tuple[np.ndarray, np.ndarray]":
    """[N, 16, 224, 224, 3] RGB segments (32 for a whole video, 1 for a live window) -> (VideoMAE [N, 768], CLIP [N, 512]) float16, in the models' precision.

    Used by the Kaggle extraction that produced the training features and by the review of an uploaded recording.
    """
    import torch

    dtype = next(vmae.parameters()).dtype

    def normalise(x: np.ndarray, mean, std):
        t = torch.from_numpy(x.copy()).to(device).permute(0, 3, 1, 2).to(dtype) / 255.0
        return (t - torch.tensor(mean, device=device).view(1, 3, 1, 1).to(dtype)) / torch.tensor(std, device=device).view(1, 3, 1, 1).to(dtype)

    count = len(seg)
    with torch.no_grad():
        flat = seg.reshape(-1, 224, 224, 3)
        v = []
        for i in range(0, count, 8):
            x = normalise(flat[i * 16:(i + 8) * 16], (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
            v.append(vmae(pixel_values=x.reshape(-1, 16, 3, 224, 224)).last_hidden_state.mean(1).float().cpu().numpy())
            if progress:
                progress(min(i + 8, count) / count * 0.8)
        c = normalise(seg[:, ::4].reshape(-1, 224, 224, 3), (0.48145466, 0.4578275, 0.40821073),
                      (0.26862954, 0.26130258, 0.27577711))
        c = torch.cat([clip(pixel_values=c[i:i + 64]).image_embeds for i in range(0, len(c), 64)])
    return np.concatenate(v).astype(np.float16), c.reshape(count, 4, -1).float().mean(1).cpu().numpy().astype(np.float16)


def training_normals(train_list: str, work: Path, n: int = 200):
    """The training normals of person_ucf.py (same list, size limit, seed and count), read from the large archive."""
    from ucf_normal import ARCHIVE, RangeFile, http_range

    listed = {Path(x).name for x in train_list.split() if x.startswith("Training")}
    with urllib.request.urlopen(urllib.request.Request(BASE + ARCHIVE, method="HEAD"), timeout=120) as r:
        size = int(r.headers["Content-Length"])
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(http_range(BASE + ARCHIVE), size), 8 << 20))
    members = sorted((m for m in z.infolist() if Path(m.filename).name in listed and m.file_size < 300e6),
                     key=lambda m: m.filename)
    random.Random(42).shuffle(members)
    for m in members[:n]:
        path = work / Path(m.filename).name
        with z.open(m) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8 << 20)
        yield path.name, path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="/kaggle/temp/ucf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--normals", action="store_true", help="only the training normals that person_ucf.py used")
    a = ap.parse_args()
    deadline = time.time() + a.hours * 3600
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=True)
    import torch
    from transformers import CLIPVisionModelWithProjection, VideoMAEForVideoClassification

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vmae = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics").videomae
    vmae = vmae.half().eval().to(device)
    clip = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16").half().eval().to(device)

    def features(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return segment_features(seg, vmae, clip, device)

    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    lists = []
    for name in ("Anomaly_Train.txt", "Anomaly_Test.txt"):
        fetch(BASE + "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/" + name, work / name)
        lists.append((work / name).read_text())
    todo, rows, failed, seen = wanted(*lists), [], [], set()

    def save() -> None:
        np.savez_compressed(out / ("ucf_normals.npz" if a.normals else "ucf_segments.npz"), paths=np.array([r[0] for r in rows]),
                            split=np.array([r[1] for r in rows]), labels=np.array([r[2] for r in rows]),
                            vmae=np.stack([r[3] for r in rows]), clip=np.stack([r[4] for r in rows]),
                            classes=np.array(CLASSES))

    if a.normals:
        for name, path in training_normals(lists[0], work):
            seg = read_frames(path)
            path.unlink()
            if seg is None:
                failed.append(name)
                continue
            rows.append((name, "train", 0, *features(seg)))
            if len(rows) % 20 == 0:
                print(len(rows), "normals", flush=True)
                save()
        save()
        print("normals", len(rows), "failed", failed, flush=True)
        return

    for archive in ARCHIVES:
        if time.time() > deadline:
            print("time limit: stopping before", archive, flush=True)
            break
        zpath = work / archive
        fetch(BASE + archive, zpath)
        normal_train = archive.startswith("Normal_Videos_for")
        with zipfile.ZipFile(zpath) as z:
            jobs = []
            for member in z.namelist():
                name = Path(member).name
                if not name.endswith(".mp4") or name in seen:
                    continue
                if normal_train:
                    if todo.get(name, ("", ""))[0] == "test":
                        continue
                    split, cls = "train", "Normal"
                elif name in todo:
                    split, cls = todo[name]
                else:
                    continue
                seen.add(name)
                jobs.append((member, name, split, cls))

            def decode(job):
                path = Path(z.extract(job[0], work / "x"))
                seg = read_frames(path)
                path.unlink()
                return seg

            with cf.ThreadPoolExecutor(4) as pool:
                for start in range(0, len(jobs), 8):
                    if time.time() > deadline:
                        break
                    batch = jobs[start:start + 8]
                    for (_, name, split, cls), seg in zip(batch, pool.map(decode, batch)):
                        if seg is None:
                            failed.append(name)
                            continue
                        rows.append((name, split, CLASSES.index(cls), *features(seg)))
                    if start % 40 == 0:
                        print(len(rows), archive, start, "/", len(jobs), flush=True)
        zpath.unlink()
        save()
    print("counts", {s: int(sum(r[1] == s for r in rows)) for s in ("train", "test")}, "failed", failed, flush=True)


if __name__ == "__main__":
    main()

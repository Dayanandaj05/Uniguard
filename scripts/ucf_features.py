"""UCF-Crime subset: 32 segments per video -> MobileNetV2 features; fine-tuned VideoMAE scores on test videos.

Meant for Kaggle. Sultani, Chen and Shah, CVPR 2018, via the Hugging Face mirror jinmang2/ucf_crime
(research use; not redistributed). Splits are the authors' anomaly-detection lists. Normal TRAINING
videos are the small event-recognition set, because the full ones are 72 GB.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE = "https://huggingface.co/datasets/jinmang2/ucf_crime/resolve/main/"
CLASSES = ["Normal", "Assault", "Burglary", "Fighting", "Robbery", "Shoplifting"]
ARCHIVES = ["Anomaly-Videos-Part-1.zip", "Anomaly-Videos-Part-2.zip", "Anomaly-Videos-Part-3.zip",
            "Anomaly-Videos-Part-4.zip", "Testing_Normal_Videos.zip", "Normal_Videos_for_Event_Recognition.zip"]
SEGMENTS, FRAMES = 32, 16


def wanted(train_list: str, test_list: str) -> dict[str, tuple[str, str]]:
    """video basename -> (split, class) for the chosen classes."""
    out: dict[str, tuple[str, str]] = {}
    for split, text in (("test", test_list), ("train", train_list)):
        for line in text.split():
            folder, name = line.split("/")[0], line.split("/")[-1]
            cls = "Normal" if "Normal" in folder else folder
            if cls in CLASSES and not folder.startswith("Training"):
                out.setdefault(name, (split, cls))
    return out


def segment_indices(n: int) -> np.ndarray:
    """[32, 16] frame indices: 32 equal segments, 16 uniform frames in each."""
    edges = np.linspace(0, n, SEGMENTS + 1)
    return np.stack([np.clip(np.linspace(a, b - 1, FRAMES).round(), 0, n - 1) for a, b in
                     zip(edges[:-1], edges[1:])]).astype(int)


def read_frames(path: Path) -> np.ndarray | None:
    """[32, 16, 224, 224, 3] RGB, decoding once; None if the video cannot be read."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        return None
    idx = segment_indices(n)
    need, got, i, last = set(idx.ravel().tolist()), {}, 0, None
    while i <= idx.max():
        if not cap.grab():
            break
        if i in need:
            ok, f = cap.retrieve()
            if ok:
                last = got[i] = cv2.cvtColor(cv2.resize(f, (224, 224)), cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    if last is None:
        return None
    return np.stack([np.stack([got.get(int(j), last) for j in row]) for row in idx])


def fetch(url: str, dest: Path) -> None:
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", str(dest), url], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="/kaggle/temp/ucf")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=True)
    import torch
    import torchvision

    from final_rwf_test import find_weights
    from scripts.preprocess_rwf import embed
    from src.features.videomae import finetuned_scorer

    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
    backbone = torchvision.models.mobilenet_v2(weights=weights).features.eval().to(device)
    vmae = finetuned_scorer(device, find_weights())  # fail before downloading if not attached
    lists = []
    for name in ("Anomaly_Train.txt", "Anomaly_Test.txt"):
        fetch(BASE + "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/" + name, work / name)
        lists.append((work / name).read_text())
    todo, rows, failed = wanted(*lists), [], []
    for archive in ARCHIVES:
        zpath = work / archive
        fetch(BASE + archive, zpath)
        normal_train = archive.startswith("Normal_Videos_for")
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                name = Path(member).name
                if not name.endswith(".mp4"):
                    continue
                if normal_train:
                    if todo.get(name, ("", ""))[0] == "test" or any(r[0] == name for r in rows):
                        continue
                    split, cls = "train", "Normal"
                elif name in todo:
                    split, cls = todo[name]
                else:
                    continue
                path = Path(z.extract(member, work / "x"))
                seg = read_frames(path)
                path.unlink()
                if seg is None:
                    failed.append(name)
                    continue
                flat = seg.reshape(-1, 224, 224, 3)
                feats = np.concatenate([embed(backbone, flat[i:i + 64], device) for i in range(0, len(flat), 64)])
                feats = feats.reshape(SEGMENTS, FRAMES, -1).astype(np.float32).mean(1).astype(np.float16)
                score = np.array([vmae(list(s)) for s in seg] if split == "test" else [np.nan] * SEGMENTS)
                rows.append((name, split, CLASSES.index(cls), feats, score.astype(np.float32)))
                if len(rows) % 25 == 0:
                    print(len(rows), archive, flush=True)
        zpath.unlink()
    np.savez_compressed(out / "ucf_features.npz", paths=np.array([r[0] for r in rows]),
                        split=np.array([r[1] for r in rows]), labels=np.array([r[2] for r in rows]),
                        feats=np.stack([r[3] for r in rows]), videomae=np.stack([r[4] for r in rows]),
                        classes=np.array(CLASSES))
    counts = {s: {c: sum(r[1] == s and r[2] == i for r in rows) for i, c in enumerate(CLASSES)}
              for s in ("train", "test")}
    print("counts", counts, "failed", failed, flush=True)


if __name__ == "__main__":
    main()

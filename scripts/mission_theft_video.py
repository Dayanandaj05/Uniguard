"""Theft: a video model on wide person crops, judged on shops it did not see (mission S6, rule S6-V; Kaggle GPU).

    python scripts/mission_theft_video.py --out DIR

UCF-Crime TRAINING videos only (the test list is read to exclude it). MNNIT is a development set.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mission_fall_train import BASE as BACKBONE, MEAN, STD, damage  # noqa: E402
from mission_fall_windows import count, crop_box, curl, jpegs, read  # noqa: E402
from ucf_features import ARCHIVES, BASE, fetch  # noqa: E402
from ucf_normal import ARCHIVE, RangeFile, http_range  # noqa: E402

from src.features.windows import sample_indices, window_bounds  # noqa: E402

MNNIT = "https://data.mendeley.com/public-api/zip/r3yjf35hzr/download/1"
MOST, NORMALS, SEED = 20, 60, 42


def windows(path: Path, detector) -> list[list[np.ndarray]]:
    """Up to MOST 5 s windows of a video, each 16 JPEG frames cropped around the people; empty scenes dropped."""
    frames_n, fps = count(path)
    if not frames_n:
        return []
    bounds = window_bounds(frames_n, fps)
    if len(bounds) > MOST:
        bounds = [bounds[i] for i in np.linspace(0, len(bounds) - 1, MOST).round().astype(int)]
    out = []
    for start, end in bounds:
        picks = [start + int(i) for i in sample_indices(end - start)]
        frames = read(path, set(picks))
        clip = [frames[p] for p in picks if p in frames]
        if len(clip) < 16:
            continue
        box = crop_box(clip, detector)
        if box is not None:
            out.append(jpegs([f[box[1]:box[3], box[0]:box[2]] for f in clip]))
    return out


def mnnit(work: Path, detector):
    """[(label, windows)] per clip."""
    archive = work / "mnnit.zip"
    curl(MNNIT, archive)
    folder = work / "mnnit"
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder)
    for inner in list(folder.rglob("*.zip")):
        with zipfile.ZipFile(inner) as z:
            z.extractall(inner.with_suffix(""))
    out = []
    for video in sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".mp4", ".avi")):
        name = str(video.relative_to(folder)).lower()
        if "shoplift" not in video.parent.name.lower() and "normal" not in video.parent.name.lower():
            print("unlabelled", name, flush=True)
            continue
        got = windows(video, detector)
        if got:
            out.append((int("shoplift" in video.parent.name.lower()), got))
    archive.unlink()
    return out


def ucf(work: Path, detector):
    """[(label, windows)] per training video: all shoplifting ones and NORMALS normal ones."""
    lists = {}
    for name in ("Anomaly_Train.txt", "Anomaly_Test.txt"):
        fetch(BASE + "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/" + name, work / name)
        lists[name] = (work / name).read_text().split()
    test = {Path(line).name for line in lists["Anomaly_Test.txt"]}
    thefts = {Path(line).name for line in lists["Anomaly_Train.txt"] if line.split("/")[0] == "Shoplifting"} - test
    out = []
    for archive in [a for a in ARCHIVES if a.startswith("Anomaly")] + [ARCHIVE]:
        with urllib.request.urlopen(urllib.request.Request(BASE + archive, method="HEAD"), timeout=120) as r:
            size = int(r.headers["Content-Length"])
        z = zipfile.ZipFile(io.BufferedReader(RangeFile(http_range(BASE + archive), size), 8 << 20))
        members = z.infolist()
        if archive == ARCHIVE:
            videos = [m for m in members if m.filename.endswith(".mp4") and Path(m.filename).name not in test
                      and m.file_size < 300e6]
            members = [videos[int(i)] for i in np.linspace(0, len(videos) - 1, min(NORMALS, len(videos)))]
            label = 0
        else:
            members = [m for m in members if Path(m.filename).name in thefts]
            label = 1
        for member in members:
            path = work / Path(member.filename).name
            with z.open(member) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
            got = windows(path, detector)
            path.unlink()
            if got:
                out.append((label, got))
        print(archive, len(out), "videos so far", flush=True)
    return out


def tensor(blobs: list[np.ndarray], train: bool) -> np.ndarray:
    frames = [cv2.resize(cv2.imdecode(b, 1), (224, 224)) for b in blobs]
    if train:
        frames = [cv2.resize(f, (224, 224)) for f in damage(frames)]
    x = np.stack(frames)[..., ::-1].astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32)


def scores(model, clips: list) -> list[float]:
    """Theft probability of every window in `clips` (each 16 JPEG frames)."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(clips), 16):
            x = torch.from_numpy(np.stack([tensor(c, False) for c in clips[i:i + 16]])).cuda()
            with torch.autocast("cuda"):
                out += model(pixel_values=x).logits.float().softmax(-1)[:, 1].cpu().tolist()
    return out


def train(videos: list, epochs: int, multiple_instance: bool):
    """Fine-tune on videos. With multiple_instance, a theft video teaches through its highest window only."""
    import torch
    from transformers import VideoMAEForVideoClassification

    torch.manual_seed(SEED)
    random.seed(SEED)
    model = VideoMAEForVideoClassification.from_pretrained(BACKBONE, num_labels=2, ignore_mismatched_sizes=True).cuda()
    head = [p for n, p in model.named_parameters() if n.startswith(("classifier", "fc_norm"))]
    body = [p for n, p in model.named_parameters() if not n.startswith(("classifier", "fc_norm"))]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-5}, {"params": head, "lr": 3e-4}], weight_decay=0.05)
    scaler = torch.amp.GradScaler()
    n_theft = sum(y for y, _ in videos)
    for epoch in range(epochs):
        examples = []
        for y, wins in videos:
            if y and multiple_instance:
                s = scores(model, wins) if epoch else None
                examples.append((wins[int(np.argmax(s))] if s else random.choice(wins), 1))
            else:
                examples.append((random.choice(wins), y))
        # balance the two classes
        theft = [e for e in examples if e[1]]
        normal = [e for e in examples if not e[1]]
        more = theft if len(theft) < len(normal) else normal
        examples += random.choices(more, k=abs(len(normal) - len(theft)))
        random.shuffle(examples)
        model.train()
        total, steps = 0.0, 0
        for i in range(0, len(examples) - 7, 8):
            x = torch.from_numpy(np.stack([tensor(c, True) for c, _ in examples[i:i + 8]])).cuda()
            y = torch.tensor([lab for _, lab in examples[i:i + 8]]).cuda()
            opt.zero_grad()
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(model(pixel_values=x).logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, steps = total + loss.item(), steps + 1
        print(f"epoch {epoch} loss {total / max(steps, 1):.3f} thefts {n_theft}", flush=True)
    return model


def judge(model, videos: list) -> dict:
    from sklearn.metrics import roc_auc_score

    y = np.array([v[0] for v in videos])
    s = np.array([max(scores(model, v[1])) for v in videos])
    limit = float(np.quantile(s[y == 0], 0.95))
    return {"videos": int(len(y)), "thefts": int(y.sum()), "auc": float(roc_auc_score(y, s)),
            "caught_at_5pct_false": float((s[y == 1] > limit).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "ultralytics"], check=True)
    from ultralytics import YOLO

    work = Path("/kaggle/temp/theft")
    work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    detector = YOLO("yolov8n.pt")
    lab = mnnit(work, detector)
    print("mnnit", len(lab), sum(y for y, _ in lab), flush=True)
    out = {"data_source": "MNNIT Shoplifting 2022 (development) and UCF-Crime training shoplifting/normal videos"}

    def save() -> None:
        (a.out / "theft_video.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1), flush=True)

    others = ucf(work, detector)
    print("ucf", len(others), sum(y for y, _ in others), flush=True)
    model = train(lab, 8, False)
    out["mnnit_to_ucf"] = judge(model, others)
    model.half().save_pretrained(a.out / "theft_mnnit", safe_serialization=True)
    save()
    out["ucf_to_mnnit"] = judge(train(others, 8, True), lab)
    save()
    order = np.random.default_rng(SEED).permutation(len(lab))
    folds = []
    for k in range(5):
        held = set(order[k::5].tolist())
        model = train([v for i, v in enumerate(lab) if i not in held], 6, False)
        folds.append(judge(model, [v for i, v in enumerate(lab) if i in held]))
    out["within_mnnit_5fold"] = {k: float(np.mean([f[k] for f in folds])) for k in ("auc", "caught_at_5pct_false")}
    save()


if __name__ == "__main__":
    main()

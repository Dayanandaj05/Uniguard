"""Fine-tune VideoMAE-Base end to end for falls on the windows of scripts/mission_fall_windows.py (Kaggle, 2 T4s).

    python scripts/mission_fall_train.py --out DIR [--epochs 6] [--per-epoch 5000] [--runs a,b]

Runs, most important first (each saves its own file, so a cut-off session still leaves results):
  lodo_{view}_{fold}        train on every dataset but the fold, score the fold  (view: full or crop)
  final_{view}              train on everything, keep the weights
  nosyn_{view}_{fold}       as lodo, without the synthetic clips: does OF-Syn help?
Three MEVA cameras are never trained on; every run scores them, as a false-alarm check on real surveillance.
No tuning or locked set is in these windows.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

BASE = "MCG-NJU/videomae-base-finetuned-kinetics"  # CC BY-NC 4.0: research use
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
FOLDS = {"le2i": ("le2i",), "mcfd": ("mcfd",), "small": ("urfd", "gmdcsa")}
CHECK_CAMERAS = ("G341", "G301", "G331")
VIEWS = ("full", "crop")


def run_names() -> list[str]:
    return ([f"lodo_{v}_{f}" for f in FOLDS for v in VIEWS] + [f"final_{v}" for v in VIEWS]
            + [f"nosyn_{v}_{f}" for f in FOLDS for v in VIEWS])


def split(rows: list[dict], name: str) -> tuple[list[int], list[int]]:
    """(training indices, scoring indices) of a run."""
    kind, _, *rest = name.split("_")
    fold = FOLDS[rest[0]] if rest else ()
    train, score = [], []
    for i, r in enumerate(rows):
        check = r["dataset"] == "meva" and any(f".{c}" in r["video"] for c in CHECK_CAMERAS)
        if check or r["dataset"] in fold:
            score.append(i)
        elif not (kind == "nosyn" and r["dataset"] == "ofsyn"):
            train.append(i)
    return train, score


def weights_for(rows: list[dict], train: list[int]) -> np.ndarray:
    """Half the draws are falls; inside a class every dataset counts by the square root of its size."""
    count: dict[tuple, int] = {}
    for i in train:
        key = (rows[i]["label"], rows[i]["dataset"])
        count[key] = count.get(key, 0) + 1
    total = {c: sum(n ** 0.5 for (label, _), n in count.items() if label == c) for c in (0, 1)}
    return np.array([0.5 / total[rows[i]["label"]] / count[(rows[i]["label"], rows[i]["dataset"])] ** 0.5
                     for i in train])


def damage(frames: list[np.ndarray]) -> list[np.ndarray]:
    """What a cheap camera does to a picture: each effect at random, the same for every frame of the window."""
    h, w = frames[0].shape[:2]
    if random.random() < 0.5:  # a slightly different framing
        s = random.uniform(0.8, 1.0)
        ch, cw = int(h * s), int(w * s)
        y, x = random.randint(0, h - ch), random.randint(0, w - cw)
        frames = [f[y:y + ch, x:x + cw] for f in frames]
    if random.random() < 0.5:
        frames = [f[:, ::-1] for f in frames]
    if random.random() < 0.3:  # few pixels on the person
        side = random.randint(80, 170)
        frames = [cv2.resize(cv2.resize(f, (side, side), interpolation=cv2.INTER_AREA), (224, 224)) for f in frames]
    if random.random() < 0.25:  # a dim room
        gain, gamma = random.uniform(0.3, 0.8), random.uniform(1.0, 1.8)
        lut = (255 * gain * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
        frames = [cv2.LUT(np.ascontiguousarray(f), lut) for f in frames]
    if random.random() < 0.4:  # heavy compression
        q = [cv2.IMWRITE_JPEG_QUALITY, random.randint(15, 60)]
        frames = [cv2.imdecode(cv2.imencode(".jpg", np.ascontiguousarray(f), q)[1], 1) for f in frames]
    if random.random() < 0.15:  # dropped frames: hold the previous one
        step = random.choice((2, 3))
        frames = [frames[i - i % step] for i in range(len(frames))]
    return frames


class Windows:
    """One view of every window, kept as JPEG bytes in memory."""

    def __init__(self, inputs: Path, view: str) -> None:
        first = 0 if view == "full" else 16
        self.rows, self.jpegs = [], []
        for path in sorted(inputs.rglob("shard_*.npz")):
            z = np.load(path)
            data, ends = z["data"], np.concatenate([[0], z["ends"]])
            for i, row in enumerate(json.loads(str(z["rows"]))):
                self.rows.append(row)
                self.jpegs.append([data[ends[j]:ends[j + 1]].copy() for j in range(32 * i + first, 32 * i + first + 16)])
        if not self.rows:
            raise SystemExit(f"no shards under {inputs}")

    def clip(self, i: int, train: bool) -> np.ndarray:
        frames = [cv2.resize(cv2.imdecode(b, 1), (224, 224)) for b in self.jpegs[i]]
        if train:
            frames = [cv2.resize(f, (224, 224)) if f.shape[:2] != (224, 224) else f for f in damage(frames)]
        x = np.stack(frames)[..., ::-1].astype(np.float32) / 255.0
        return ((x - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32)


class Set_:
    def __init__(self, data: Windows, index: list[int], train: bool) -> None:
        self.data, self.index, self.train = data, index, train

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, k: int):
        i = self.index[k]
        return self.data.clip(i, self.train), self.data.rows[i]["label"]


def one_run(name: str, data: Windows, out: Path, epochs: int, per_epoch: int, batch: int = 8) -> None:
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from transformers import VideoMAEForVideoClassification

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    train, score = split(data.rows, name)
    model = VideoMAEForVideoClassification.from_pretrained(BASE, num_labels=2, ignore_mismatched_sizes=True).cuda()
    sampler = WeightedRandomSampler(weights_for(data.rows, train), per_epoch, replacement=True)
    tr = DataLoader(Set_(data, train, True), batch, sampler=sampler, num_workers=2, drop_last=True,
                    persistent_workers=True)
    head = [p for n, p in model.named_parameters() if n.startswith(("classifier", "fc_norm"))]
    body = [p for n, p in model.named_parameters() if not n.startswith(("classifier", "fc_norm"))]
    opt = torch.optim.AdamW([{"params": body, "lr": 2e-5}, {"params": head, "lr": 4e-4}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-5, 4e-4], total_steps=epochs * len(tr), pct_start=0.15)
    scaler, began, losses = torch.amp.GradScaler(), time.time(), []
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for x, y in tr:
            opt.zero_grad()
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(model(pixel_values=x.cuda()).logits, y.cuda())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        losses.append(total / len(tr))
        print(f"{name} epoch {epoch} loss {losses[-1]:.4f} {time.time() - began:.0f}s", flush=True)
    model.eval()
    scores = []
    with torch.no_grad():
        for x, _ in DataLoader(Set_(data, score, False), 16, num_workers=2):
            with torch.autocast("cuda"):
                logits = model(pixel_values=x.cuda()).logits
            scores += logits.float().softmax(-1)[:, 1].cpu().tolist()
    with (out / f"{name}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "video", "start", "label", "score"])
        for i, s in zip(score, scores):
            r = data.rows[i]
            w.writerow([r["dataset"], r["video"], r["start"], r["label"], f"{s:.6f}"])
    if name.startswith("final"):
        model.half().save_pretrained(out / name, safe_serialization=True)
    (out / f"{name}.json").write_text(json.dumps(
        {"data_source": "fall training windows (docs/build/DATA_SOURCES.csv)", "run": name, "n_train": len(train),
         "n_scored": len(score), "epochs": epochs, "per_epoch": per_epoch, "loss": losses,
         "seconds": time.time() - began}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", default="/kaggle/input")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--per-epoch", type=int, default=5000)
    ap.add_argument("--runs", default="")
    ap.add_argument("--hours", type=float, default=7.0, help="start no new run after this long")
    ap.add_argument("--gpu", type=int, default=-1, help="set by the script itself")
    ap.add_argument("--began", type=float, default=0.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.gpu < 0 and not next(Path(a.inputs).rglob("shard_*.npz"), None):  # the windows job's output is zipped
        unpacked = Path("/kaggle/temp/shards")
        for archive in Path(a.inputs).rglob("out.zip"):
            zipfile.ZipFile(archive).extractall(unpacked / archive.parent.name)
        a.inputs = str(unpacked)
        sys.argv += ["--inputs", a.inputs]
    names = a.runs.split(",") if a.runs else run_names()
    if a.gpu < 0:  # the parent: one worker per GPU, both taking runs from the same list
        import torch

        n = max(1, torch.cuda.device_count())
        workers = [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--gpu", str(g), "--began",
                                     str(time.time())], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
                   for g in range(n)]
        codes = [w.wait() for w in workers]
        done = sorted(p.stem for p in out.glob("*.json"))
        print("done:", done, "exit codes:", codes, flush=True)
        sys.exit(0 if done else 1)
    cache: dict[str, Windows] = {}
    for name in names:
        claim = out / f"{name}.claim"
        try:
            claim.touch(exist_ok=False)
        except FileExistsError:
            continue
        if (time.time() - a.began) / 3600 > a.hours:
            print("out of time before", name, flush=True)
            break
        view = name.split("_")[1]
        if view not in cache:
            cache.clear()  # one view at a time in memory
            cache[view] = Windows(Path(a.inputs), view)
        try:
            one_run(name, cache[view], out, a.epochs, a.per_epoch)
        except Exception as err:  # one broken run must not lose the others
            print(name, "FAILED", type(err).__name__, err, flush=True)


if __name__ == "__main__":
    main()

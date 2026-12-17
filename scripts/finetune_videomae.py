"""Fine-tune a Kinetics-pretrained VideoMAE on OUR RWF training split (meant for a Kaggle GPU).

Epoch selection uses our validation split (carved from train). The official RWF `val` folder, which is
our test set, is never read: every clip path must start with `train/`.
Base weights: MCG-NJU/videomae-base-finetuned-kinetics (CC BY-NC 4.0, non-commercial).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.windows import sample_indices

BASE = "MCG-NJU/videomae-base-finetuned-kinetics"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_split(path: Path) -> dict[str, list[tuple[str, int]]]:
    """(relative path, label) lists for train and val only."""
    out: dict[str, list[tuple[str, int]]] = {"train": [], "val": []}
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] in out:
                if not r["path"].startswith("train/"):
                    raise ValueError(f"train/val clip outside train/: {r['path']}")
                out[r["split"]].append((r["path"], int(r["label"])))
    return out


class Clips(Dataset):
    """16 uniform frames; one random crop and flip per clip when training."""

    def __init__(self, root: Path, items: list[tuple[str, int]], train: bool, size: int = 224) -> None:
        self.root, self.items, self.train, self.size = root, items, train, size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        rel, label = self.items[i]
        cap, frames = cv2.VideoCapture(str(self.root / rel)), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            raise OSError(f"cannot read {rel}")
        picked = [frames[int(j)] for j in sample_indices(len(frames))]
        h, w = picked[0].shape[:2]
        scale = random.uniform(0.7, 1.0) if self.train else 1.0
        ch, cw = int(h * scale), int(w * scale)
        y = random.randint(0, h - ch) if self.train else 0
        x = random.randint(0, w - cw) if self.train else 0
        flip = self.train and random.random() < 0.5
        clip = np.stack([cv2.resize(f[y:y + ch, x:x + cw], (self.size, self.size))[..., ::-1] for f in picked])
        if flip:
            clip = clip[:, :, ::-1]
        clip = (clip.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(clip.transpose(0, 3, 1, 2).copy()), label


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Fight probability (label 1) and labels."""
    model.eval()
    scores, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            logits = model(pixel_values=x.to(device)).logits
        scores += logits.float().softmax(-1)[:, 1].cpu().tolist()
        labels += y.tolist()
    return np.array(scores), np.array(labels)


def train(model: torch.nn.Module, data: dict[str, Dataset], device: str, out: Path,
          epochs: int, batch: int, lr: float, workers: int) -> list[dict]:
    """Train, keep the epoch with the best validation AUC, write val predictions for it."""
    tr = DataLoader(data["train"], batch, shuffle=True, num_workers=workers, drop_last=True)
    va = DataLoader(data["val"], batch, num_workers=workers)
    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": lr * 20}], weight_decay=0.05)
    steps = epochs * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr * 20], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    history, best = [], -1.0
    for epoch in range(epochs):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in tr:
            opt.zero_grad()
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(pixel_values=x.to(device)).logits, y.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        scores, labels = predict(model, va, device)
        auc = float(roc_auc_score(labels, scores))
        history.append({"epoch": epoch, "loss": total / len(tr), "val_auc": auc,
                        "val_acc_at_0.5": float(((scores >= 0.5) == labels).mean()), "seconds": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)
        if auc > best:
            best = auc
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                       out / "videomae_finetuned.pt")
            with (out / "val_scores.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["path", "label", "score"])
                w.writerows((p, l, s) for (p, l), s in zip(data["val"].items, scores))
    return history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", help="folder containing train/; found under /kaggle/input if omitted")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from transformers import VideoMAEForVideoClassification

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.root:
        root = Path(a.root)
    else:
        roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
        assert len(roots) == 1, roots
        root = roots[0]
    items = read_split(Path(a.split_csv))
    missing = [p for s in items.values() for p, _ in s if not (root / p).is_file()]
    assert not missing, f"{len(missing)} clips missing, e.g. {missing[:3]}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VideoMAEForVideoClassification.from_pretrained(
        BASE, num_labels=2, id2label={0: "NonFight", 1: "Fight"}, label2id={"NonFight": 0, "Fight": 1},
        ignore_mismatched_sizes=True).to(device)
    data = {s: Clips(root, items[s], s == "train") for s in items}
    history = train(model, data, device, out, a.epochs, a.batch, a.lr, workers=4)
    (out / "history.json").write_text(json.dumps(
        {"data_source": "RWF-2000 train folder (our train / val split)", "base_model": BASE, "args": vars(a),
         "n_train": len(items["train"]), "n_val": len(items["val"]), "history": history}, indent=2))


if __name__ == "__main__":
    main()

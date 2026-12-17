"""Paper 1: MobileNetV2-BiLSTM violence detector, in the paper's three steps (Kaggle GPU).

baseline = frozen ImageNet MobileNetV2 + BiLSTM; finetuned = backbone fine-tuned; cata = fine-tuned
plus motion-aware temporal attention (our reading of the abstract; no code was published).

rwf:  our train / validation split carved from the RWF `train` folder. The official test is not read.
rlvs: Real Life Violence Situations (the paper's dataset). It has no official split, so a seeded
      stratified 70/15/15 split by file is used; its test part is scored once per configuration.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_rwf import MEAN, STD, motion_energy
from src.features.windows import sample_indices
from src.models.violence_head import ViolenceHead

CONFIGS = {"baseline": (False, "mean"), "finetuned": (True, "mean"), "cata": (True, "cata")}


class Model(torch.nn.Module):
    """Per-frame MobileNetV2 features into the BiLSTM head."""

    def __init__(self, finetune: bool, variant: str) -> None:
        super().__init__()
        weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
        self.backbone = torchvision.models.mobilenet_v2(weights=weights).features
        self.backbone.requires_grad_(False)
        self.first_trained = 14 if finetune else len(self.backbone)  # last five blocks
        self.backbone[self.first_trained:].requires_grad_(True)
        self.head = ViolenceHead(variant)

    def train(self, mode: bool = True) -> "Model":
        super().train(mode)
        self.backbone.eval()  # keep ImageNet batch-norm statistics
        return self

    def forward(self, x: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))
        f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1).view(b, t, -1)
        return self.head(f, motion)[0]


def rwf_items(split_csv: Path, root: Path) -> dict[str, list[tuple[Path, int]]]:
    out: dict[str, list[tuple[Path, int]]] = {"train": [], "val": []}
    with split_csv.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] in out:
                assert r["path"].startswith("train/"), r["path"]
                out[r["split"]].append((root / r["path"], int(r["label"])))
    return out


def rlvs_items(root: Path, seed: int = 42) -> dict[str, list[tuple[Path, int]]]:
    files: dict[str, tuple[Path, int]] = {}  # by name: the Kaggle copy holds the set twice
    for label, folder in ((0, "NonViolence"), (1, "Violence")):
        for p in sorted(root.rglob("*")):
            if p.parent.name == folder and p.suffix.lower() in {".mp4", ".avi"}:
                files.setdefault(p.name, (p, label))
    items = list(files.values())
    labels = [y for _, y in items]
    train, rest = train_test_split(items, test_size=0.3, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=[y for _, y in rest], random_state=seed)
    return {"train": train, "val": val, "test": test}


def load_small(path: Path) -> np.ndarray:
    """16 uniform RGB frames at 224x224. Frames are shrunk as they are read: RLVS has long HD videos."""
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (224, 224)))
    cap.release()
    if not frames:
        raise ValueError("no frames decoded")
    return np.stack([cv2.cvtColor(frames[int(i)], cv2.COLOR_BGR2RGB) for i in sample_indices(len(frames))])


def decode(items: list[tuple[Path, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Every readable clip as uint8 [N, 16, 224, 224, 3]; decoded once into one preallocated array."""
    clips = np.zeros((len(items), 16, 224, 224, 3), np.uint8)
    labels = np.zeros(len(items), int)
    n = 0
    for path, label in items:
        try:
            clips[n] = load_small(path)
        except ValueError as e:
            print("skipped", path.name, e, flush=True)
            continue
        labels[n] = label
        n += 1
    return clips[:n], labels[:n]


def batch_tensors(clips: np.ndarray, train: bool, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    out, motion = [], []
    for c in clips:
        if train:
            size = int(224 * random.uniform(0.8, 1.0))
            y, x = random.randint(0, 224 - size), random.randint(0, 224 - size)
            c = np.stack([cv2.resize(f[y:y + size, x:x + size], (224, 224)) for f in c])
            if random.random() < 0.5:
                c = c[:, :, ::-1]
        motion.append(motion_energy(np.ascontiguousarray(c)))
        out.append((c.astype(np.float32) / 255.0 - MEAN) / STD)
    x = torch.from_numpy(np.stack(out)).permute(0, 1, 4, 2, 3)
    return x.to(device), torch.from_numpy(np.stack(motion)).to(device)


@torch.no_grad()
def predict(model: Model, clips: np.ndarray, device: str, batch: int = 16) -> np.ndarray:
    model.eval()
    return np.concatenate([torch.sigmoid(model(*batch_tensors(clips[i:i + batch], False, device))).cpu().numpy()
                           for i in range(0, len(clips), batch)])


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """At a fixed 0.5 threshold."""
    hit = p >= 0.5
    return {"n": int(len(y)), "auc": float(roc_auc_score(y, p)), "accuracy": float(accuracy_score(y, hit)),
            "precision": float(precision_score(y, hit, zero_division=0)),
            "recall": float(recall_score(y, hit)), "f1": float(f1_score(y, hit))}


def fit(name: str, data: dict, device: str, epochs: int, out: Path) -> dict:
    finetune, variant = CONFIGS[name]
    model = Model(finetune, variant).to(device)
    clips, labels = data["train"]
    groups = [{"params": model.head.parameters(), "lr": 5e-4}]
    if finetune:
        groups.append({"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 3e-5})
    opt = torch.optim.AdamW(groups, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, history, state = -1.0, [], None
    for epoch in range(epochs):
        model.train()
        total, order = 0.0, np.random.permutation(len(labels))
        for i in range(0, len(order) - 7, 8):
            idx = order[i:i + 8]
            opt.zero_grad()
            target = torch.from_numpy(labels[idx]).float().to(device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(*batch_tensors(clips[idx], True, device)), target)
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        val = metrics(data["val"][1], predict(model, data["val"][0], device))
        history.append({"epoch": epoch, "loss": total / (len(order) // 8), **val})
        print(name, json.dumps(history[-1]), flush=True)
        if val["auc"] > best:
            best, state = val["auc"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    torch.save(state, out / f"{name}.pt")
    result = {"history": history, "val": max(history, key=lambda h: h["auc"])}
    if "test" in data:
        p = predict(model, data["test"][0], device)
        result["test"] = metrics(data["test"][1], p)
        np.savez(out / f"{name}_test_scores.npz", labels=data["test"][1], scores=p)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["rwf", "rlvs"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="/kaggle/input")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if a.dataset == "rwf":
        roots = sorted({p.parent.parent for p in Path(a.root).rglob("train/Fight")})
        assert len(roots) == 1, roots
        items = rwf_items(Path(a.split_csv), roots[0])
    else:
        items = rlvs_items(Path(a.root))
    data = {s: decode(v) for s, v in items.items()}
    print({s: len(v[1]) for s, v in data.items()}, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for name in CONFIGS:
        results[name] = fit(name, data, device, a.epochs, out)
        (out / f"cata_{a.dataset}.json").write_text(json.dumps(
            {"data_source": {"rwf": "RWF-2000 train folder (our train / val split)",
                             "rlvs": "Real Life Violence Situations, own 70/15/15 split"}[a.dataset],
             "epoch_selection": "best validation AUC", "threshold": 0.5,
             "n": {s: len(v[1]) for s, v in data.items()}, "results": results}, indent=2))


if __name__ == "__main__":
    main()

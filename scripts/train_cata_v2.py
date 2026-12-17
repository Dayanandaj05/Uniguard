"""Retrain the violence model with more data and stronger augmentation (Kaggle GPU).

Training data, by name: `rwf` (our RWF train split), `rwf_rlvs` (plus the RLVS train split) and `all`
(plus 5 s windows of UCF-Crime NORMAL training videos, as surveillance negatives). The epoch is picked on
RWF validation AUC. The official RWF test folder is never read; RLVS test is scored but never trained on.

The comparison rule, fixed before any run: recall on RWF validation fights at the threshold that lets
through at most 5% of held-out UCF normal windows, averaged over seeds; a data set is only preferred
if its mean RWF validation AUC is no more than 0.01 below that of `rwf`.

Example: python scripts/train_cata_v2.py --runs rwf:cata:0 all:cata:0 --out /kaggle/temp/out
"""
from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_rwf import MEAN, STD, motion_energy
from src.models.cata import Model
from train_cata import CONFIGS, load_small, predict, rlvs_items, rwf_items
from ucf_features import BASE, fetch
from ucf_normal import ARCHIVE, RangeFile, http_range

DENSE = 24  # frames kept per training clip, so that each epoch can pick a different 16
BUDGET = 0.05


def dense_frames(frames: list[np.ndarray]) -> np.ndarray:
    """DENSE uniform frames (BGR in, RGB out) from an already-resized clip."""
    picks = np.linspace(0, len(frames) - 1, DENSE).round().astype(int)
    return np.stack([cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in picks])


def read_dense(path: Path) -> np.ndarray | None:
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (224, 224)))
    cap.release()
    return dense_frames(frames) if frames else None


def jitter_picks(rng: random.Random, have: int = DENSE, want: int = 16) -> np.ndarray:
    """One random frame from each of `want` equal slices, in order."""
    edges = np.linspace(0, have, want + 1)
    return np.array([rng.randrange(int(a), max(int(a) + 1, int(np.ceil(b)))) for a, b in
                     zip(edges[:-1], edges[1:])]).clip(0, have - 1)


def augment(clip: np.ndarray, rng: random.Random) -> np.ndarray:
    """[DENSE, 224, 224, 3] -> 16 frames with one shared random crop, flip and colour change."""
    c = clip[jitter_picks(rng, len(clip))]
    size = int(224 * rng.uniform(0.7, 1.0))
    y, x = rng.randint(0, 224 - size), rng.randint(0, 224 - size)
    c = np.stack([cv2.resize(f[y:y + size, x:x + size], (224, 224)) for f in c])
    if rng.random() < 0.5:
        c = c[:, :, ::-1]
    c = c.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    if rng.random() < 0.15:
        c = np.repeat(c.mean(-1, keepdims=True), 3, -1)
    return np.clip(c, 0, 255).astype(np.uint8)


def recall_at_budget(positive: np.ndarray, normal: np.ndarray, budget: float = BUDGET) -> tuple[float, float]:
    """(threshold letting through at most `budget` of `normal`, share of `positive` reaching it)."""
    ordered = np.sort(normal)[::-1]
    allowed = int(budget * len(ordered))
    t = float(np.nextafter(ordered[allowed], np.inf))
    return t, float((positive >= t).mean())


def normal_windows(work: Path, videos: int, per_video: int, held: int) -> tuple[np.ndarray, np.ndarray]:
    """(train windows [N, DENSE, ...], held-out windows [M, 16, ...]) from UCF normal training videos."""
    work.mkdir(parents=True, exist_ok=True)
    fetch(BASE + "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/Anomaly_Train.txt", work / "train.txt")
    listed = {Path(x).name for x in (work / "train.txt").read_text().split() if x.startswith("Training")}
    with urllib.request.urlopen(urllib.request.Request(BASE + ARCHIVE, method="HEAD"), timeout=120) as r:
        size = int(r.headers["Content-Length"])
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(http_range(BASE + ARCHIVE), size), 8 << 20))
    members = sorted((m for m in z.infolist() if Path(m.filename).name in listed and m.file_size < 150e6),
                     key=lambda m: m.filename)
    random.Random(7).shuffle(members)
    train, val, rng = [], [], random.Random(7)
    for i, m in enumerate(members[: held + videos]):
        path = work / Path(m.filename).name
        with z.open(m) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8 << 20)
        cap = cv2.VideoCapture(str(path))
        n, length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(5 * (cap.get(cv2.CAP_PROP_FPS) or 30.0))
        for _ in range(per_video):
            cap.set(cv2.CAP_PROP_POS_FRAMES, rng.randint(0, max(0, n - length)))
            frames = []
            while len(frames) < length:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(cv2.resize(f, (224, 224)))
            if len(frames) < 16:
                continue
            if i < held:  # sampled exactly as the live pipeline samples a window
                picks = np.linspace(0, len(frames) - 1, 16).round().astype(int)
                val.append(np.stack([cv2.cvtColor(frames[j], cv2.COLOR_BGR2RGB) for j in picks]))
            else:
                train.append(dense_frames(frames))
        cap.release()
        path.unlink()
        if i % 25 == 0:
            print("normal video", i, flush=True)
    return np.stack(train), np.stack(val)


def stack(items: list[tuple[Path, int]], reader) -> tuple[np.ndarray, np.ndarray]:
    """Decode into one preallocated array; unreadable clips are reported and dropped."""
    clips, labels, n = None, np.zeros(len(items), int), 0
    for path, label in items:
        try:
            clip = reader(path)
        except ValueError:
            clip = None
        if clip is None:
            print("skipped", path.name, flush=True)
            continue
        if clips is None:
            clips = np.zeros((len(items), *clip.shape), np.uint8)
        clips[n], labels[n] = clip, label
        n += 1
    return clips[:n], labels[:n]


def fit(model: Model, parts: list[tuple[np.ndarray, np.ndarray]], val: tuple[np.ndarray, np.ndarray],
        finetune: bool, device: str, epochs: int, seed: int) -> tuple[dict, list[dict]]:
    """Train on the clips of all `parts` together; return the best-AUC state and the history."""
    index = [(p, i) for p, (_, y) in enumerate(parts) for i in range(len(y))]
    labels = np.concatenate([y for _, y in parts])
    weight = torch.tensor(float((labels == 0).sum() / max((labels == 1).sum(), 1)), device=device)
    groups = [{"params": model.head.parameters(), "lr": 5e-4}]
    if finetune:
        groups.append({"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": 3e-5})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    rng, order_rng = random.Random(seed), np.random.default_rng(seed)
    best, history, state = -1.0, [], None
    for epoch in range(epochs):
        model.train()
        total, order = 0.0, order_rng.permutation(len(index))
        for i in range(0, len(order) - 15, 16):
            batch = [index[j] for j in order[i:i + 16]]
            clips = [augment(parts[p][0][k], rng) for p, k in batch]
            x = torch.from_numpy(np.stack([(c.astype(np.float32) / 255.0 - MEAN) / STD for c in clips]))
            motion = torch.from_numpy(np.stack([motion_energy(c) for c in clips]))
            target = torch.tensor([float(parts[p][1][k]) for p, k in batch], device=device)
            opt.zero_grad()
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                logits = model(x.permute(0, 1, 4, 2, 3).to(device), motion.to(device))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        auc = float(roc_auc_score(val[1], predict(model, val[0], device)))
        history.append({"epoch": epoch, "loss": total / max(len(order) // 16, 1), "rwf_val_auc": auc})
        print(json.dumps(history[-1]), flush=True)
        if auc > best:
            best, state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return state, history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True, help="data:variant:seed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="/kaggle/input")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many clips per set, one epoch")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = [r.split(":") for r in a.runs]
    wanted = {d for d, _, _ in runs}

    def cut(items: list) -> list:
        return random.Random(0).sample(items, min(a.limit, len(items))) if a.limit else items

    roots = sorted({p.parent.parent for p in Path(a.root).rglob("train/Fight")})
    assert len(roots) == 1, roots
    rwf = rwf_items(Path(a.split_csv), roots[0])
    rlvs = rlvs_items(Path(a.root))
    train = {"rwf": stack(cut(rwf["train"]), read_dense)}
    if wanted - {"rwf"}:
        train["rlvs"] = stack(cut(rlvs["train"]), read_dense)
    counts = (4, 2, 4) if a.limit else (200, 4, 80)
    ucf_train, ucf_val = normal_windows(Path("/kaggle/temp/ucfn"), *counts)
    train["ucf"] = (ucf_train, np.zeros(len(ucf_train), int))
    held = {"rwf_val": stack(cut(rwf["val"]), load_small), "rlvs_val": stack(cut(rlvs["val"]), load_small),
            "rlvs_test": stack(cut(rlvs["test"]), load_small),
            "ucf_val": (ucf_val, np.zeros(len(ucf_val), int))}
    print({k: len(v[1]) for k, v in (train | held).items()}, flush=True)
    sources = {"rwf": ["rwf"], "rwf_rlvs": ["rwf", "rlvs"], "all": ["rwf", "rlvs", "ucf"]}
    results: dict = {"data_source": "RWF-2000 train folder (our split), RLVS (own split), UCF-Crime normal "
                                    "training videos", "epochs": a.epochs, "runs": {}}
    for data, variant, seed in runs:
        tag = f"{data}-{variant}-{seed}"
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        finetune, head = CONFIGS[variant]
        model = Model(finetune, head).to(device)
        print("run", tag, flush=True)
        state, history = fit(model, [train[s] for s in sources[data]], held["rwf_val"], finetune, device,
                             1 if a.limit else a.epochs, int(seed))
        model.load_state_dict(state)
        torch.save(state, out / f"{tag}.pt")
        scores = {k: predict(model, c, device) for k, (c, _) in held.items()}
        np.savez(out / f"{tag}_scores.npz", **scores, **{f"{k}_labels": y for k, (_, y) in held.items()})
        y = held["rwf_val"][1]
        t, recall = recall_at_budget(scores["rwf_val"][y == 1], scores["ucf_val"])
        results["runs"][tag] = {
            "history": history, "rwf_val_auc": float(roc_auc_score(y, scores["rwf_val"])),
            "threshold_at_ucf_budget": t, "rwf_val_recall_at_budget": recall,
            **{f"{k}_auc": float(roc_auc_score(held[k][1], scores[k])) for k in ("rlvs_val", "rlvs_test")}}
        (out / "cata_v2.json").write_text(json.dumps(results, indent=2))
        print(tag, json.dumps({k: v for k, v in results["runs"][tag].items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()

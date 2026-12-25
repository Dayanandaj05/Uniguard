"""Overnight Stage 1/2: fine-tune VideoMAE (all layers) for violence, on Kaggle.

Stages (selection rules are code, fixed before any result):
  smoke   16 clips, 1 epoch, then resume to 2 (checks checkpoint save and resume).
  screen  RWF group split (train 1344 / val 256): Base and Large, mean-pool and CATA heads, then a person-crop
          run of the winner. Winner = best val accuracy; within 1 point, Base beats Large and CATA beats mean.
          Cropping is adopted only if it gains more than 1 point.
  cv      grouped 5-fold CV (all official train clips). Epoch E = best mean fold accuracy (E >= 4);
          threshold = best accuracy on out-of-fold scores. Then one model on all clips for E epochs.
          RLVS (--dataset rlvs): fixed 6 epochs, threshold 0.5, near-duplicates grouped by frame hashes.
  test    ONE read of the RWF official val folder with the pre-registered models and threshold.

The RWF `val` folder is opened only by the `test` stage.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.violence_head import ViolenceHead  # noqa: E402

IDS = {"base": "MCG-NJU/videomae-base-finetuned-kinetics", "large": "MCG-NJU/videomae-large-finetuned-kinetics"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CACHE = Path(os.environ.get("UG_CACHE", "/kaggle/temp/clipcache"))
EPOCHS = 8
cv2.setNumThreads(1)


# ---------------------------------------------------------------- data
def rwf_train_items(root: Path, split_csv: Path) -> list[dict]:
    """Official-train clips only, with our split and source group."""
    with split_csv.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] in ("train", "val")]
    assert all(r["path"].startswith("train/") for r in rows)
    return [{"id": f"{r['split']}_{i:05d}", "path": str(root / r["path"]), "name": r["path"],
             "label": int(r["label"]), "group": r["group"], "split": r["split"]} for i, r in enumerate(rows)]


def rlvs_items(root: Path) -> list[dict]:
    files: dict[str, tuple[Path, int]] = {}
    for label, folder in ((0, "NonViolence"), (1, "Violence")):
        for p in sorted(root.rglob("*")):
            if p.parent.name == folder and p.suffix.lower() in {".mp4", ".avi"}:
                files.setdefault(p.name, (p, label))
    return [{"id": f"rlvs_{i:05d}", "path": str(p), "name": n, "label": y} for i, (n, (p, y)) in enumerate(files.items())]


def find_rwf_root() -> Path:
    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
    assert len(roots) == 1, roots
    return roots[0]


def decode_one(item: dict) -> tuple[str, np.ndarray | None]:
    """32 uniform frames, short side 256, stored as JPEG; returns 8 frame hashes (dHash bits)."""
    out = CACHE / f"{item['id']}.pkl"
    cap = cv2.VideoCapture(item["path"])
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = np.linspace(0, max(n - 1, 0), 32).round().astype(int)
    got, i = {}, 0
    need = set(want.tolist())
    while i <= want[-1]:
        if not cap.grab():
            break
        if i in need:
            ok, f = cap.retrieve()
            if ok:
                s = 256 / min(f.shape[:2])
                got[i] = cv2.resize(f, (round(f.shape[1] * s), round(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
        i += 1
    cap.release()
    if not got:
        return item["id"], None
    keys = np.array(sorted(got))
    frames = [got[int(keys[np.abs(keys - w).argmin()])] for w in want]
    out.write_bytes(pickle.dumps({"jpg": [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                                          for f in frames], "box": None}))
    hashes = []
    for f in frames[2::4]:
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
        hashes.append((g[:, 1:] > g[:, :-1]).ravel())
    return item["id"], np.stack(hashes)


def build_cache(items: list[dict]) -> dict[str, np.ndarray]:
    CACHE.mkdir(parents=True, exist_ok=True)
    with cf.ProcessPoolExecutor(os.cpu_count()) as pool:
        out = dict(pool.map(decode_one, items, chunksize=8))
    bad = [k for k, v in out.items() if v is None]
    print("decoded", len(out) - len(bad), "failed", len(bad), flush=True)
    return {k: v for k, v in out.items() if v is not None}


def near_duplicate_groups(ids: list[str], hashes: dict[str, np.ndarray], limit: int = 8) -> list[int]:
    """Union-find over clips whose median per-frame Hamming distance is at most `limit`."""
    h = np.stack([hashes[i] for i in ids]).astype(np.int8)  # [N, 8, 64]
    parent = list(range(len(ids)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(ids)):
        d = np.median(np.abs(h[a + 1:] - h[a]).sum(2), axis=1)
        for b in np.where(d <= limit)[0]:
            parent[find(a + 1 + int(b))] = find(a)
    return [find(a) for a in range(len(ids))]


def add_person_boxes(items: list[dict]) -> None:
    """Union box of detected people over 8 frames (fractions); None when fewer than 2 people are ever seen."""
    from ultralytics import YOLO
    det = YOLO("weights/yolov8n.pt" if Path("weights/yolov8n.pt").exists() else "yolov8n.pt")
    for it in items:
        path = CACHE / f"{it['id']}.pkl"
        d = pickle.loads(path.read_bytes())
        frames = [cv2.imdecode(np.frombuffer(j, np.uint8), 1) for j in d["jpg"][2::4]]
        boxes = [r.boxes.xyxy.cpu().numpy() for r in det.predict(frames, classes=[0], conf=0.25, verbose=False,
                                                                 device=0 if torch.cuda.is_available() else "cpu")]
        if max(len(b) for b in boxes) >= 2:
            b = np.concatenate(boxes)
            h, w = frames[0].shape[:2]
            x1, y1, x2, y2 = b[:, 0].min() / w, b[:, 1].min() / h, b[:, 2].max() / w, b[:, 3].max() / h
            px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            d["box"] = (max(0, x1 - px), max(0, y1 - py), min(1, x2 + px), min(1, y2 + py))
            path.write_bytes(pickle.dumps(d))


def augment(frames: list[np.ndarray]) -> list[np.ndarray]:
    """One random resized crop, flip, colour and light geometric change, shared by all frames of the clip."""
    h, w = frames[0].shape[:2]
    for _ in range(10):
        area, ratio = h * w * random.uniform(0.5, 1.0), math.exp(random.uniform(math.log(0.75), math.log(1.333)))
        cw, ch = int(round(math.sqrt(area * ratio))), int(round(math.sqrt(area / ratio)))
        if cw <= w and ch <= h:
            break
    else:
        cw, ch = w, h
    x, y = random.randint(0, w - cw), random.randint(0, h - ch)
    out = [cv2.resize(f[y:y + ch, x:x + cw], (224, 224)) for f in frames]
    if random.random() < 0.5:
        out = [f[:, ::-1] for f in out]
    gain, bias, sat = random.uniform(0.7, 1.3), random.uniform(-25, 25), random.uniform(0.7, 1.3)
    op = random.choice(["rotate", "shear", "shift", "sharp", "none"])
    mat = None
    if op == "rotate":
        mat = cv2.getRotationMatrix2D((112, 112), random.uniform(-12, 12), 1.0)
    elif op == "shear":
        s = random.uniform(-0.15, 0.15)
        mat = np.float32([[1, s, -112 * s], [0, 1, 0]])
    elif op == "shift":
        mat = np.float32([[1, 0, random.uniform(-22, 22)], [0, 1, random.uniform(-22, 22)]])
    done = []
    for f in out:
        f = np.ascontiguousarray(f)
        if mat is not None:
            f = cv2.warpAffine(f, mat, (224, 224), borderMode=cv2.BORDER_REFLECT)
        if op == "sharp":
            f = cv2.addWeighted(f, 1.5, cv2.GaussianBlur(f, (0, 0), 1.0), -0.5, 0)
        g = f.astype(np.float32)
        grey = g.mean(2, keepdims=True)
        done.append(np.clip((grey + (g - grey) * sat) * gain + bias, 0, 255).astype(np.uint8))
    return done


class Clips(Dataset):
    def __init__(self, items: list[dict], train: bool, crop: bool = False, flip: bool = False) -> None:
        self.items, self.train, self.crop, self.flip = items, train, crop, flip

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        d = pickle.loads((CACHE / f"{it['id']}.pkl").read_bytes())
        idx = np.linspace(0, 31, 16).round().astype(int)
        if self.train:
            idx = np.sort(np.clip(idx + np.random.randint(-1, 2, 16), 0, 31))
        frames = [cv2.imdecode(np.frombuffer(d["jpg"][j], np.uint8), 1) for j in idx]
        if self.crop and d["box"] is not None:
            h, w = frames[0].shape[:2]
            x1, y1, x2, y2 = d["box"]
            frames = [f[int(y1 * h):max(int(y2 * h), int(y1 * h) + 8), int(x1 * w):max(int(x2 * w), int(x1 * w) + 8)]
                      for f in frames]
        frames = augment(frames) if self.train else [cv2.resize(f, (224, 224)) for f in frames]
        if self.flip:
            frames = [f[:, ::-1] for f in frames]
        rgb = np.stack(frames)[..., ::-1]
        return torch.from_numpy(rgb.copy()), it["label"]


def seed_worker(_: int) -> None:
    random.seed(torch.initial_seed() % 2**31)
    np.random.seed(torch.initial_seed() % 2**31)


def tensors(rgb: torch.Tensor, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised [B,16,3,224,224] and motion energy pooled to the 8 token time steps."""
    x = rgb.to(device, non_blocking=True).float() / 255.0
    grey = x.mean(-1)
    diff = (grey[:, 1:] - grey[:, :-1]).abs().mean((2, 3))
    motion = torch.cat([diff[:, :1], diff], 1)
    motion = (motion.view(len(x), 8, 2).mean(2) - 0.03) / 0.03
    x = (x - torch.from_numpy(MEAN).to(device)) / torch.from_numpy(STD).to(device)
    return x.permute(0, 1, 4, 2, 3), motion


# ---------------------------------------------------------------- model
class ViolenceVideoMAE(torch.nn.Module):
    """VideoMAE backbone; head = mean pooling, or BiLSTM + CATA motion attention over the 8 token time steps."""

    def __init__(self, size: str, head: str, pretrained: bool = True, drop_path: float = 0.1) -> None:
        super().__init__()
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification, VideoMAEModel
        if pretrained:
            full = VideoMAEForVideoClassification.from_pretrained(IDS[size])
            self.backbone, norm = full.videomae, full.fc_norm
        else:
            cfg = VideoMAEConfig.from_pretrained(IDS[size])
            self.backbone, norm = VideoMAEModel(cfg), None
        d = self.backbone.config.hidden_size
        self.kind, self.size = head, size
        self.norm = norm if norm is not None else torch.nn.LayerNorm(d)
        self.head = ViolenceHead("cata", feat_dim=d) if head == "cata" else torch.nn.Linear(d, 1)
        layers = self.layers()
        for i, layer in enumerate(layers):
            self._drop_path(layer, drop_path * i / max(len(layers) - 1, 1))

    def layers(self):
        enc = getattr(self.backbone, "encoder", None)
        return enc.layer if enc is not None else self.backbone.layers

    @staticmethod
    def _drop_path(layer: torch.nn.Module, p: float) -> None:
        inner = layer.forward

        def forward(hidden, *args, **kwargs):
            out = inner(hidden, *args, **kwargs)
            if not layer.training or p <= 0:
                return out
            y = out[0] if isinstance(out, tuple) else out
            keep = (torch.rand(len(y), 1, 1, device=y.device) >= p).to(y.dtype) / (1 - p)
            y = hidden + (y - hidden) * keep
            return (y, *out[1:]) if isinstance(out, tuple) else y

        layer.forward = forward

    def forward(self, x: torch.Tensor, motion: torch.Tensor):
        tokens = self.backbone(pixel_values=x).last_hidden_state  # [B, 8*196, D]
        if self.kind == "mean":
            return self.head(self.norm(tokens.mean(1))).squeeze(-1), None
        steps = self.norm(tokens.reshape(len(x), 8, -1, tokens.shape[-1]).mean(2))
        return self.head(steps, motion)


def param_groups(model: ViolenceVideoMAE, lr: float, head_lr: float, decay: float = 0.75) -> list[dict]:
    n = len(model.layers())
    groups: dict[tuple, dict] = {}
    for name, p in model.named_parameters():
        parts = name.split(".")
        if name.startswith("head"):
            layer, rate = n + 1, head_lr
        else:
            nums = [int(s) for s in parts if s.isdigit()]
            layer = n + 1 if name.startswith("norm") else 0 if "embeddings" in name else nums[0] + 1 if nums else n
            rate = lr * decay ** (n + 1 - layer)
        wd = 0.0 if p.ndim <= 1 else 0.05
        groups.setdefault((layer, wd, rate), {"params": [], "lr": rate, "weight_decay": wd})["params"].append(p)
    return list(groups.values())


# ---------------------------------------------------------------- one training run
@torch.no_grad()
def predict(model, items: list[dict], device: str, crop: bool, flip: bool = False, batch: int = 8) -> np.ndarray:
    if not items:
        return np.zeros(0)
    model.eval()
    out = []
    for rgb, _ in DataLoader(Clips(items, False, crop, flip), batch, num_workers=2):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logit = model(*tensors(rgb, device))[0]
        out.append(torch.sigmoid(logit.float()).cpu().numpy())
    return np.concatenate(out)


def train_run(job: dict) -> None:
    """job: name, out, size, head, crop, train (ids), val (ids), items, epochs, stop_after, deadline, keep_from."""
    out = Path(job["out"]) / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    random.seed(42), np.random.seed(42), torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_id = {i["id"]: i for i in job["items"]}
    train = [by_id[i] for i in job["train"]]
    val = [by_id[i] for i in job["val"]]
    probe = random.Random(0).sample(train, min(256, len(train)))  # train accuracy without augmentation
    crop, epochs = job["crop"], job["epochs"]
    micro = 8 if job["size"] == "base" else 2
    accum = 8 // micro
    model = ViolenceVideoMAE(job["size"], job["head"]).to(device)
    model.backbone.gradient_checkpointing_enable()
    loader = DataLoader(Clips(train, True, crop), micro, shuffle=True, num_workers=2, drop_last=True,
                        worker_init_fn=seed_worker)
    steps = max(len(loader) // accum, 1)
    opt = torch.optim.AdamW(param_groups(model, 5e-5, 5e-4), betas=(0.9, 0.999))
    warm = steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + math.cos(math.pi * min((s - warm) / max(steps * epochs - warm, 1), 1.0))) * 0.98 + 0.02)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    history, start = [], 0
    last = CACHE / f"{job['name']}_last.pt"  # a retried job resumes from here
    if last.exists():
        s = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"]), sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        history, start = s["history"], s["epoch"] + 1
        print(job["name"], "resumed at epoch", start, flush=True)
    stop = job.get("stop_after") or epochs
    for epoch in range(start, stop):
        t0, total, count = time.time(), 0.0, 0
        model.train()
        opt.zero_grad()
        for k, (rgb, y) in enumerate(loader):
            if k >= steps * accum:
                break
            s = job.get("smoothing", 0.1)  # 0.1 squeezes confident scores under 0.95 (mission S3-V)
            target = y.float().to(device) * (1 - s) + s / 2
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logit = model(*tensors(rgb, device))[0]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), target)
            scaler.scale(loss / accum).backward()
            total, count = total + float(loss.detach()), count + 1
            if (k + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt), scaler.update(), opt.zero_grad()
                sched.step()
        yv = np.array([i["label"] for i in val])
        pv = predict(model, val, device, crop)
        pf = predict(model, val, device, crop, flip=True) if job.get("tta") else pv
        pt = predict(model, probe, device, crop)
        np.savez(out / f"preds_e{epoch + 1}.npz", ids=np.array(job["val"]), y=yv, p=pv, p_flip=pf)
        row = {"epoch": epoch + 1, "loss": total / max(count, 1),
               "train_acc": float(((pt >= 0.5) == np.array([i["label"] for i in probe])).mean()),
               "val_acc": float(((pv >= 0.5) == yv).mean()) if len(yv) else None,
               "val_auc": float(roc_auc_score(yv, pv)) if len(set(yv.tolist())) > 1 else None,
               "seconds": round(time.time() - t0)}
        history.append(row)
        print(job["name"], json.dumps(row), flush=True)
        (out / "history.json").write_text(json.dumps({"job": {k: job[k] for k in ("name", "size", "head", "crop", "epochs")},
                                                      "n_train": len(train), "n_val": len(val), "history": history}, indent=1))
        if job.get("keep_from") and epoch + 1 >= job["keep_from"]:
            torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()},
                       CACHE / f"{job['name']}_e{epoch + 1}.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "history": history}, CACHE / f"{job['name']}.tmp")
        os.replace(CACHE / f"{job['name']}.tmp", last)
        if time.time() + row["seconds"] * 1.2 > job["deadline"]:
            print(job["name"], "stopping for the time limit", flush=True)
            break
    if not job.get("keep_last"):
        last.unlink(missing_ok=True)
    if job.get("save_final"):
        torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()},
                   Path(job["out"]) / f"{job['name']}.pt")


def run_jobs(jobs: list[dict], out: Path) -> None:
    """One subprocess per GPU; a failed job is retried once, then logged and skipped."""
    gpus = max(torch.cuda.device_count(), 1)
    queue, running = list(jobs), {}
    tries: dict[str, int] = {}
    while queue or running:
        for g in range(gpus):
            if g not in running and queue:
                job = queue.pop(0)
                path = CACHE / f"job_{job['name']}.json"
                path.write_text(json.dumps(job))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                running[g] = (job, subprocess.Popen([sys.executable, __file__, "--job", str(path)], env=env))
        time.sleep(5)
        for g, (job, p) in list(running.items()):
            if p.poll() is not None:
                del running[g]
                if p.returncode:
                    tries[job["name"]] = tries.get(job["name"], 0) + 1
                    print("FAILED", job["name"], "attempt", tries[job["name"]], flush=True)
                    if tries[job["name"]] < 2:
                        queue.insert(0, job)


def history(out: Path, name: str) -> list[dict]:
    f = out / name / "history.json"
    return json.loads(f.read_text())["history"] if f.exists() else []


def best_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Threshold with the highest accuracy (midpoint of the best cut, nearest 0.5 on ties)."""
    s = np.unique(p)
    cuts = np.concatenate([[0.5], (s[1:] + s[:-1]) / 2])
    acc = np.array([((p >= c) == y).mean() for c in cuts])
    top = cuts[acc >= acc.max() - 1e-12]
    t = float(top[np.abs(top - 0.5).argmin()])
    return t, float(acc.max())


# ---------------------------------------------------------------- stages
def screen(items: list[dict], out: Path, deadline: float, smoke: bool) -> None:
    train = [i["id"] for i in items if i["split"] == "train"]
    val = [i["id"] for i in items if i["split"] == "val"]

    def job(size: str, head: str, crop: bool = False) -> dict:
        return {"name": f"{size}_{head}" + ("_crop" if crop else ""), "out": str(out), "size": size, "head": head,
                "crop": crop, "train": train, "val": val, "items": items, "epochs": EPOCHS, "deadline": deadline,
                "tta": False}

    run_jobs([job("base", "cata"), job("base", "mean"), job("large", "cata"), job("large", "mean")], out)

    def top(name: str) -> float:
        return max((h["val_acc"] for h in history(out, name)), default=0.0)

    scores = {f"{s}_{h}": top(f"{s}_{h}") for s in IDS for h in ("cata", "mean")}
    best = max(scores.values())
    near = [k for k, v in scores.items() if v >= best - 0.01]
    winner = sorted(near, key=lambda k: (not k.startswith("base"), not k.endswith("cata"), -scores[k]))[0]
    size, head = winner.split("_")
    add_person_boxes(items)
    run_jobs([job(size, head, crop=True)], out)
    scores[winner + "_crop"] = top(winner + "_crop")
    crop = scores[winner + "_crop"] > scores[winner] + 0.01
    (out / "selection.json").write_text(json.dumps(
        {"data_source": "RWF-2000 official train folder, our group split (train 1344, val 256)",
         "rule": "best val accuracy; within 1 point Base over Large, CATA over mean; crop only if +1 point",
         "scores": scores, "size": size, "head": head, "crop": crop}, indent=2))


def cross_validate(items: list[dict], hashes: dict, out: Path, deadline: float, size: str, head: str, crop: bool,
                   dataset: str, smoothing: float = 0.1) -> None:
    ids = [i["id"] for i in items]
    y = np.array([i["label"] for i in items])
    if dataset == "rlvs":
        groups = near_duplicate_groups(ids, hashes)
        for it, g in zip(items, groups):
            it["group"] = str(g)
        print("near-duplicate groups:", len(set(groups)), "of", len(ids), flush=True)
    groups = [i["group"] for i in items]
    epochs = 6 if dataset == "rlvs" else EPOCHS
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(ids, y, groups))
    if crop:
        add_person_boxes(items)
    base = {"out": str(out), "size": size, "head": head, "crop": crop, "items": items, "epochs": epochs,
            "deadline": deadline, "smoothing": smoothing}
    run_jobs([base | {"name": f"fold{k}", "train": [ids[i] for i in tr], "val": [ids[i] for i in te],
                      "tta": dataset == "rwf", "keep_from": 4 if dataset == "rwf" else None}
              for k, (tr, te) in enumerate(splits)], out)
    reached = [len(history(out, f"fold{k}")) for k in range(5)]
    assert min(reached) >= 4, f"folds incomplete: {reached}"
    if dataset == "rlvs":
        e = epochs
    else:
        mean = {n: float(np.mean([history(out, f"fold{k}")[n - 1]["val_acc"] for k in range(5)]))
                for n in range(4, min(reached) + 1)}
        e = max(mean, key=mean.get)
    parts = [np.load(out / f"fold{k}" / f"preds_e{e}.npz") for k in range(5)]
    oid = np.concatenate([p["ids"] for p in parts])
    oy = np.concatenate([p["y"] for p in parts])
    op = np.concatenate([p["p"] for p in parts])
    ofold = np.concatenate([np.full(len(p["y"]), k) for k, p in enumerate(parts)])
    tta = False
    if dataset == "rwf":
        t, acc = best_threshold(oy, op)
        if acc < 0.90:  # the one improvement round that is in code: flip-averaged two-view inference
            two = (op + np.concatenate([p["p_flip"] for p in parts])) / 2
            t2, acc2 = best_threshold(oy, two)
            if acc2 > acc:
                op, t, acc, tta = two, t2, acc2, True
    else:
        t, acc = 0.5, float(((op >= 0.5) == oy).mean())
    name = {i["id"]: i for i in items}
    with (out / "oof.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "group", "fold", "label", "p"])
        for i, yy, pp, k in zip(oid, oy, op, ofold):
            w.writerow([name[str(i)]["name"], name[str(i)]["group"], int(k), int(yy), float(pp)])
    fold_acc = [float(((op[ofold == k] >= t) == oy[ofold == k]).mean()) for k in range(5)]
    res = {"data_source": f"{dataset.upper()} grouped 5-fold CV" + (" on the official train folder" if dataset == "rwf" else
                          " on all clips, near-duplicates grouped (cross-validation, not P1's split)"),
           "n": len(oy), "size": size, "head": head, "crop": crop, "epochs": e, "schedule_epochs": epochs,
           "threshold": t, "tta_flip": tta, "oof_accuracy": acc, "oof_auc": float(roc_auc_score(oy, op)),
           "fold_accuracy": fold_acc, "fold_mean": float(np.mean(fold_acc)), "fold_std": float(np.std(fold_acc)),
           "model_id": IDS[size]}
    (out / "cv.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    if dataset == "rwf":
        import shutil
        for k in range(5):
            shutil.copy(CACHE / f"fold{k}_e{e}.pt", out / f"fold{k}.pt")
        run_jobs([base | {"name": "final", "train": ids, "val": [], "stop_after": e, "save_final": True}], out)


def test_stage(out: Path, prev: Path, prereg: Path) -> None:
    """One read of the official val folder with the pre-registered models."""
    reg = json.loads(prereg.read_text())
    root = find_rwf_root()
    items = [{"id": f"t_{i:04d}", "path": str(p), "name": f"val/{c}/{p.name}", "label": int(c == "Fight")}
             for i, (c, p) in enumerate((c, p) for c in ("Fight", "NonFight") for p in sorted((root / "val" / c).glob("*")))]
    build_cache(items)
    if reg["crop"]:
        add_person_boxes(items)
    items = [i for i in items if (CACHE / f"{i['id']}.pkl").exists()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores = {}
    for name in ["final"] + [f"fold{k}" for k in range(5)]:
        model = ViolenceVideoMAE(reg["size"], reg["head"], pretrained=False)
        model.load_state_dict(torch.load(next(prev.rglob(f"{name}.pt")), map_location="cpu"))
        model = model.float().to(device)
        p = predict(model, items, device, reg["crop"])
        if reg["tta_flip"]:
            p = (p + predict(model, items, device, reg["crop"], flip=True)) / 2
        scores[name] = p
        del model
    ens = np.mean([scores[f"fold{k}"] for k in range(5)], axis=0)
    with (out / "rwf_test_scores.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "label", "primary", "ensemble"])
        for it, a, b in zip(items, scores["final"], ens):
            w.writerow([it["name"], it["label"], float(a), float(b)])
    print("scored", len(items), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job")
    ap.add_argument("--stage", choices=["smoke", "screen", "cv", "test"])
    ap.add_argument("--dataset", choices=["rwf", "rlvs"], default="rwf")
    ap.add_argument("--out")
    ap.add_argument("--root")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    ap.add_argument("--prev", default="/kaggle/input")
    ap.add_argument("--prereg", default="configs/prereg_violence.json")
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--smoothing", type=float, default=0.1, help="label smoothing of the cv stage")
    a = ap.parse_args()
    if a.job:
        train_run(json.loads(Path(a.job).read_text()))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.hours * 3600
    print("gpus", torch.cuda.device_count(), flush=True)
    if a.stage == "test":
        test_stage(out, Path(a.prev), Path(a.prereg))
        return
    if a.dataset == "rlvs":
        items = rlvs_items(Path(a.root or "/kaggle/input"))
    else:
        items = rwf_train_items(Path(a.root) if a.root else find_rwf_root(), Path(a.split_csv))
    if a.stage == "smoke":
        items = items[:8] + items[-8:]
    hashes = build_cache(items)
    items = [i for i in items if i["id"] in hashes]
    if a.stage == "smoke":
        ids = [i["id"] for i in items]
        add_person_boxes(items)
        job = {"name": "smoke", "out": str(out), "size": "base", "head": "cata", "crop": True, "train": ids,
               "val": ids, "items": items, "epochs": 2, "deadline": deadline, "keep_last": True, "tta": True}
        run_jobs([job | {"stop_after": 1}], out)
        run_jobs([job], out)
        rows = history(out, "smoke")
        assert [r["epoch"] for r in rows] == [1, 2], rows
        print("SMOKE OK: checkpoint saved and resumed", flush=True)
    elif a.stage == "screen":
        screen(items, out, deadline, False)
    else:
        size, head, crop = "base", "cata", False
        found = sorted(Path(a.prev).rglob("selection.json"))
        if found:
            sel = json.loads(found[0].read_text())
            size, head, crop = sel["size"], sel["head"], sel["crop"]
        elif a.dataset == "rwf":
            raise SystemExit("cv needs the screen's selection.json")
        if a.dataset == "rlvs":
            size, crop = "base", False
        cross_validate(items, hashes, out, deadline, size, head, crop, a.dataset, a.smoothing)


if __name__ == "__main__":
    main()

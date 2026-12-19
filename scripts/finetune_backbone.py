"""E14: partial fine-tuning of a ViT backbone (CLIP ViT-B/16 or DINOv2-base) under our CATA head, on RWF-2000 (Kaggle GPU).

E5 showed frozen CLIP features under our CATA head reach 0.936 validation AUC. Here the last `--blocks` transformer blocks
(plus the final norm / projection) are trained together with the head, the way paper 1 fine-tunes the last MobileNetV2 blocks.
Our train split only; the epoch is chosen on our validation split; the official RWF val folder (our test set) is never read.
    python scripts/kaggle_job.py --user dayanandaj --name e14-ft-clip --datasets vulamnguyen/rwf2000 \
        -- scripts/finetune_backbone.py --backbone clip_b16
Rule: docs/IMPROVE_PLAN.md (E14), committed before this runs.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_rwf import motion_energy  # noqa: E402
from src.models.clip_cata import FeatureHead  # noqa: E402
from train_cata import decode, rwf_items  # noqa: E402

BACKBONES = {  # Hugging Face id, normalisation mean, std
    "clip_b16": ("openai/clip-vit-base-patch16", [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]),
    "dinov2_base": ("facebook/dinov2-base", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}


class VitCata(nn.Module):
    """ViT frame features (last `blocks` blocks trainable) -> LayerNorm -> our CATA BiLSTM head."""

    def __init__(self, backbone: str, blocks: int) -> None:
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.kind = backbone
        if backbone.startswith("clip"):
            clip = CLIPModel.from_pretrained(BACKBONES[backbone][0])
            self.vit, self.proj = clip.vision_model, clip.visual_projection
            layers, tail, d = self.vit.encoder.layers, [self.vit.post_layernorm, self.proj], self.proj.out_features
        else:
            self.vit, self.proj = AutoModel.from_pretrained(BACKBONES[backbone][0]), None
            layers, tail, d = self.vit.encoder.layer, [self.vit.layernorm], 2 * self.vit.config.hidden_size
        self.requires_grad_(False)
        for m in list(layers[len(layers) - blocks:]) + tail:
            m.requires_grad_(True)
        self.norm = nn.LayerNorm(d)
        self.head = FeatureHead("cata", d_in=d)

    def frames(self, x: torch.Tensor) -> torch.Tensor:
        """[N, 3, 224, 224] -> [N, d] frame embeddings (CLIP: projected pooled token; DINOv2: CLS ++ mean patch, as in E5)."""
        if self.proj is not None:
            return self.proj(self.vit(pixel_values=x).pooler_output)
        h = self.vit(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)

    def forward(self, x: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        f = self.norm(self.frames(x.flatten(0, 1)).float().view(b, t, -1))
        return self.head(f, motion)[0]


def tensors(clips: np.ndarray, train: bool, mean: np.ndarray, std: np.ndarray, device: str,
            motion_stats: tuple[float, float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised frames [B, 16, 3, 224, 224] and standardised motion energy [B, 16]; crop + flip when training."""
    out, motion = [], []
    for c in clips:
        if train:
            size = int(224 * random.uniform(0.8, 1.0))
            y, x = random.randint(0, 224 - size), random.randint(0, 224 - size)
            c = np.stack([cv2.resize(f[y:y + size, x:x + size], (224, 224)) for f in c])
            if random.random() < 0.5:
                c = c[:, :, ::-1]
        c = np.ascontiguousarray(c)
        motion.append((motion_energy(c) - motion_stats[0]) / motion_stats[1])
        out.append((c.astype(np.float32) / 255.0 - mean) / std)
    return (torch.from_numpy(np.stack(out)).permute(0, 1, 4, 2, 3).to(device),
            torch.from_numpy(np.stack(motion).astype(np.float32)).to(device))


@torch.no_grad()
def predict(model: VitCata, clips: np.ndarray, args: tuple, batch: int = 8) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(clips), batch):
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            outs.append(torch.sigmoid(model(*tensors(clips[i:i + batch], False, *args)).float()).cpu().numpy())
    return np.concatenate(outs)


def run(backbone: str, blocks: int, seed: int, data: dict, epochs: int, out: Path, device: str) -> dict:
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    _, mean, std = BACKBONES[backbone]
    mean, std = np.array(mean, np.float32), np.array(std, np.float32)
    (xtr, ytr), (xva, yva) = data["train"], data["val"]
    m = np.stack([motion_energy(c) for c in xtr])
    args = (mean, std, device, (float(m.mean()), float(m.std() + 1e-8)))
    model = VitCata(backbone, blocks).to(device)
    head = [p for n, p in model.named_parameters() if p.requires_grad and (n.startswith("head") or n.startswith("norm"))]
    body = [p for n, p in model.named_parameters() if p.requires_grad and not (n.startswith("head") or n.startswith("norm"))]
    opt = torch.optim.AdamW([{"params": head, "lr": 5e-4}, {"params": body, "lr": 1e-5}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32, device=device)
    best, history, best_state, best_scores = -1.0, [], None, None
    for epoch in range(epochs):
        model.train()
        t0, total, order = time.time(), 0.0, np.random.permutation(len(ytr))
        for i in range(0, len(order) - 7, 8):
            idx = order[i:i + 8]
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(*tensors(xtr[idx], True, *args))
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits.float(), torch.from_numpy(ytr[idx]).float().to(device), pos_weight=pw)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        p = predict(model, xva, args)
        auc = float(roc_auc_score(yva, p))
        history.append({"epoch": epoch, "loss": total / max(len(order) // 8, 1), "val_auc": auc, "s": round(time.time() - t0)})
        print(backbone, seed, json.dumps(history[-1]), flush=True)
        if auc > best:
            best, best_scores = auc, p
            trainable = {n for n, q in model.named_parameters() if q.requires_grad}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable}
    torch.save({"backbone": backbone, "blocks": blocks, "seed": seed, "motion_stats": args[3], "trainable_state": best_state},
               out / f"{backbone}_b{blocks}_s{seed}.pt")
    np.savez(out / f"{backbone}_b{blocks}_s{seed}_val.npz", labels=yva, scores=best_scores)
    return {"seed": seed, "best_val_auc": best, "best_epoch": int(np.argmax([h["val_auc"] for h in history])), "history": history}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", choices=list(BACKBONES), default="clip_b16")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--root", default="/kaggle/input")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: clips per split")
    a = ap.parse_args()
    roots = sorted({p.parent.parent for p in Path(a.root).rglob("train/Fight")})
    assert len(roots) == 1, roots
    items = rwf_items(Path(a.split_csv), roots[0])
    items = {s: (v[:a.limit // 2] + v[-a.limit // 2:] if a.limit else v) for s, v in items.items() if s in ("train", "val")}
    data = {s: decode(v) for s, v in items.items()}
    print({s: len(v[1]) for s, v in data.items()}, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = []
    for seed in a.seeds:
        runs.append(run(a.backbone, a.blocks, seed, data, a.epochs, out, device))
        aucs = [r["best_val_auc"] for r in runs]
        (out / f"e14_{a.backbone}.json").write_text(json.dumps(
            {"data_source": "RWF-2000 train folder: our train split (training) and validation split (epoch choice); test not read",
             "backbone": a.backbone, "blocks_trained": a.blocks, "epochs": a.epochs, "n": {s: len(v[1]) for s, v in data.items()},
             "seed_val_auc": aucs, "mean_val_auc": float(np.mean(aucs)), "runs": runs}, indent=2))


if __name__ == "__main__":
    main()

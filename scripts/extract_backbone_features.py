"""Cache frozen-backbone features (DINOv2, CLIP) for our RWF-2000 train + validation clips.

Experiment E5 (see docs/IMPROVE_PLAN.md). Same 16 uniformly spaced 224x224 frames as the live pipeline
(`scripts.preprocess_rwf.load_clip`), so a head trained on these features sees what the pipeline will feed it.

Test-set safety: only rows of `rwf_split.csv` whose split is `train` or `val` are read, and every one of them
must live under the official `train/` folder. The official val folder (our TEST set) is never opened.

    python scripts/extract_backbone_features.py --out cache/backbones      # on Kaggle: the data root is auto-detected
    python scripts/extract_backbone_features.py --data_root DIR --split_csv rwf_split.csv --out OUT
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.preprocess_rwf import load_clip  # noqa: E402  (16 frames, 224x224, RGB uint8)

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP_NORM = ((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758))

# name -> (Hugging Face id, licence, normalisation)
BACKBONES = {
    "dinov2_small": ("facebook/dinov2-small", "Apache-2.0", IMAGENET),
    "dinov2_base": ("facebook/dinov2-base", "Apache-2.0", IMAGENET),
    "clip_b16": ("openai/clip-vit-base-patch16", "MIT", CLIP_NORM),
}
FrameEncoder = Callable[[np.ndarray], np.ndarray]  # uint8 [16, 224, 224, 3] -> float16 [16, D]


def read_rows(split_csv: Path) -> list[dict[str, str]]:
    """Train and validation rows only; refuses anything outside the official train folder."""
    rows = [r for r in csv.DictReader(split_csv.open()) if r["split"] in ("train", "val")]
    bad = [r["path"] for r in rows if not r["path"].startswith("train/")]
    if bad:
        raise SystemExit(f"refusing to read clips outside the official train folder, e.g. {bad[0]}")
    return rows


def make_encoder(name: str, device: str) -> FrameEncoder:
    """Frozen encoder for one backbone. DINOv2: CLS token followed by the mean patch token; CLIP: image embedding."""
    from transformers import AutoModel, CLIPModel

    hf_id, _, (mean, std) = BACKBONES[name]
    model = (CLIPModel if name.startswith("clip") else AutoModel).from_pretrained(hf_id).eval().to(device)
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(rgb: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - m) / s
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            if name.startswith("clip"):
                out = model.get_image_features(pixel_values=x)
                out = out if torch.is_tensor(out) else out.pooler_output  # transformers 5 wraps the tensor
            else:
                h = model(pixel_values=x).last_hidden_state
                out = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
        return out.float().cpu().numpy().astype(np.float16)

    return encode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", help="folder that contains train/ (val/ is never opened); "
                                        "default: found under /kaggle/input")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    ap.add_argument("--limit", type=int, default=0, help="first N rows (smoke test)")
    a = ap.parse_args()
    if a.data_root:
        root = Path(a.data_root)
    else:
        found = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
        if len(found) != 1:
            raise SystemExit(f"expected one RWF-2000 copy under /kaggle/input, found {found}")
        root = found[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(Path(a.split_csv))[: a.limit or None]
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    encoders = {n: make_encoder(n, device) for n in a.backbones}
    feats: dict[str, list[np.ndarray]] = {n: [] for n in encoders}
    kept: list[str] = []
    fails: list[tuple[str, str]] = []
    t0 = time.time()
    for r in tqdm(rows, desc="clips"):
        try:
            rgb = load_clip(root / r["path"])
        except Exception as exc:  # unreadable clip: logged, skipped
            fails.append((r["path"], str(exc)))
            continue
        for n, enc in encoders.items():
            feats[n].append(enc(rgb))
        kept.append(r["path"])
    for n in encoders:
        np.savez(out / f"feats_{n}.npz", paths=np.array(kept), feats=np.stack(feats[n]))
    meta = {"data_source": "rwf2000 official train folder only (our train + validation splits); the official val "
                           "folder (our test set) was never opened",
            "n_clips": len(kept), "failures": fails, "device": device, "seconds": round(time.time() - t0, 1),
            "backbones": {n: {"hf_id": BACKBONES[n][0], "licence": BACKBONES[n][1],
                              "dim": int(np.stack(feats[n]).shape[-1])} for n in encoders}}
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

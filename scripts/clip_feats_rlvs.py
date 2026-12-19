"""CLIP ViT-B/16 frame embeddings and motion energy for the RLVS validation and test clips (Kaggle).

For E12 (docs/IMPROVE_PLAN.md): the CATA scores of these same clips already exist (confirm-scores, confirm-scores-val), so only
the CLIP side is new. Same decoding (`train_cata.load_small`), same embedding call as E5 / E9. RLVS only: the RWF test is not read.
    python scripts/kaggle_job.py --user dayanandaj --name e12-rlvs-clip \
        --datasets mohamedmustafa/real-life-violence-situations-dataset -- scripts/clip_feats_rlvs.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: clips per set")
    a = ap.parse_args()
    import torch

    from preprocess_rwf import motion_energy
    from src.models.clip_cata import CLIP_ID, clip_embed
    from train_cata import load_small, rlvs_items
    from transformers import CLIPModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(CLIP_ID).eval().to(device)
    items = rlvs_items(Path("/kaggle/input"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("val", "test"):
        rows = items[name][:a.limit] if a.limit else items[name]
        paths, labels, feats, motion = [], [], [], []
        for path, label in rows:
            try:
                clip = load_small(path)
            except Exception as exc:
                print("failed", path.name, repr(exc), flush=True)
                continue
            paths.append(path.name), labels.append(label)
            feats.append(clip_embed(model, clip, device).astype(np.float16)), motion.append(motion_energy(clip))
        np.savez(out / f"rlvs_{name}_clip.npz", paths=np.array(paths), labels=np.array(labels), feats=np.stack(feats),
                 motion=np.stack(motion))
        print(name, len(paths), "of", len(rows), flush=True)


if __name__ == "__main__":
    main()

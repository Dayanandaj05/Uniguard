"""CLIP ViT-B/16 embeddings + motion energy of the 400 official RWF-2000 val clips (= our TEST set), for E13 only.

SECOND TEST ACCESS (approved by Daya, 20 Dec; plan in docs/IMPROVE_PLAN.md E13, committed before this runs). Nothing is tuned
on the result. Same decoding as the first final test (`train_cata.load_small`) and the same embedding call as E5/E9/E12.
    python scripts/kaggle_job.py --user dayanandaj --name e13-rwf-test-clip \
        --datasets vulamnguyen/rwf2000 -- scripts/clip_feats_rwf_test.py --confirm_second_test
--smoke reads 4 TRAINING clips and never opens the test folder.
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
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--confirm_second_test", action="store_true")
    g.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch
    from transformers import CLIPModel

    from preprocess_rwf import motion_energy
    from src.models.clip_cata import CLIP_ID, clip_embed
    from train_cata import load_small

    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
    assert len(roots) == 1, roots
    folder = roots[0] / ("train" if a.smoke else "val")
    items = [(p, int(c == "Fight")) for c in ("Fight", "NonFight") for p in sorted((folder / c).iterdir())]
    if a.smoke:
        items = items[:2] + items[-2:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(CLIP_ID).eval().to(device)
    paths, labels, feats, motion = [], [], [], []
    for p, y in items:
        try:
            clip = load_small(p)
        except Exception as exc:
            print("failed", p.name, repr(exc), flush=True)
            continue
        paths.append(p.name), labels.append(y)
        feats.append(clip_embed(model, clip, device).astype(np.float16)), motion.append(motion_energy(clip))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / ("smoke_clip.npz" if a.smoke else "rwf_test_clip.npz"), paths=np.array(paths), labels=np.array(labels),
             feats=np.stack(feats), motion=np.stack(motion))
    print(len(paths), "of", len(items), flush=True)


if __name__ == "__main__":
    main()

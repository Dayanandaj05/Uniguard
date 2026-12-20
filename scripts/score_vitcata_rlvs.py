"""Scores of a fine-tuned ViT CATA scorer (E14: DINOv2-base or CLIP) on the RLVS validation and test clips, for E15 (Kaggle).

    python scripts/kaggle_job.py --user dayanandaj --name e15-rlvs-dino \
        --datasets mohamedmustafa/real-life-violence-situations-dataset --kernels dayanandaj/uniguard-e14-ft-dinov2 \
        -- scripts/score_vitcata_rlvs.py
RLVS only (never trained on); the RWF test is not read. Same decoding as the CATA RLVS scores (`train_cata.load_small`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefix", default="dinov2_base_b2", help="weights prefix: dinov2_base_b2 (E15) or clip_b16_b2 (E15b)")
    a = ap.parse_args()
    import torch

    from preprocess_rwf import motion_energy
    from score_confirm import from_output
    from src.models.vit_cata import VitCataScorer
    from train_cata import load_small, rlvs_items

    files = [from_output(f"{a.prefix}_s{s}.pt") for s in (0, 1, 2)]
    scorer = VitCataScorer(files, "cuda" if torch.cuda.is_available() else "cpu")
    items = rlvs_items(Path("/kaggle/input"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("val", "test"):
        rows = []
        for path, label in (items[name][:a.limit] if a.limit else items[name]):
            try:
                clip = load_small(path)
            except Exception as exc:
                print("failed", path.name, repr(exc), flush=True)
                continue
            rows.append({"path": path.name, "label": label, "dino": scorer(clip, motion_energy(clip))[0]})
        pd.DataFrame(rows).to_csv(out / f"rlvs_{name}_dino.csv", index=False)  # column "dino" = the fine-tuned scorer
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()

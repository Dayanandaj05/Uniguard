"""Write configs/vit_cata.json for the fine-tuned ViT scorer chosen by E15/E15b, and copy its weights into weights/.

    python scripts/make_vit_config.py --model dino|clip
Thresholds follow the E12 cross-domain method: Potential = the higher of the 10% (standard) / 5% (strict) budget thresholds on
RWF-validation and RLVS-validation non-fights; Critical = the higher of the 1% thresholds. Refuses a model whose E15 rule did not pass.
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for

MODELS = {"dino": ("e15_dinov2_ft", "cache/kaggle_runs/e14-ft-dinov2/out", "dinov2_base_b2", "e15-rlvs-dino", "DINOv2-base fine-tuned"),
          "clip": ("e15b_clip_ft", "cache/kaggle_runs/e14-ft-clip/out", "clip_b16_b2", "e15b-rlvs-clip", "CLIP ViT-B/16 fine-tuned")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=list(MODELS), required=True)
    tag, run, prefix, rlvs_job, name = MODELS[ap.parse_args().model]
    rlvs = json.loads(Path(sorted(glob.glob(f"outputs/experiments/*_{tag}/rlvs.json"))[-1]).read_text())
    if not rlvs["replace_clip_ensemble"]:
        sys.exit(f"{tag} did not pass its rule; no config written")
    vals = [np.load(f) for f in sorted(Path(run).glob(f"{prefix}_s*_val.npz"))]
    rwf_normals = np.mean([v["scores"] for v in vals], 0)[vals[0]["labels"] == 0]
    rv = pd.read_csv(f"cache/kaggle_runs/{rlvs_job}/out/rlvs_val_dino.csv")
    rlvs_normals = rv.dino.values[rv.label.values == 0]
    t = lambda b: max(threshold_for(rwf_normals, b), threshold_for(rlvs_normals, b))
    Path("weights").mkdir(exist_ok=True)
    files = []
    for s in (0, 1, 2):
        dst = Path("weights") / f"vit_cata_{prefix}_s{s}.pt"
        shutil.copy(Path(run) / f"{prefix}_s{s}.pt", dst)
        files.append(str(dst))
    cfg = {"data_source": f"{tag}: thresholds from RWF-validation and RLVS-validation non-fights (higher of the two)",
           "name": f"{name} + CATA head", "weights": files,
           "standard": {"t1_potential": t(0.10), "t2_critical": max(t(0.01), t(0.10))},
           "strict": {"t1_potential": t(0.05), "t2_critical": max(t(0.01), t(0.05))}}
    Path("configs/vit_cata.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()

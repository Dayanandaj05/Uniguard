"""Fine-tuned VideoMAE on the fusion clips: check parity with the Kaggle val scores, score distress tuning.

Writes cache/fusion/features_ft/features.csv (copy of features.csv with `pretrained` replaced).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_features import all_frames
from src.features.videomae import finetuned_scorer
from src.features.windows import sample_indices, window_bounds


def main() -> None:
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    score = finetuned_scorer(device)

    def clip_score(path: Path) -> float:
        frames = all_frames(path)
        fps = 30.0
        return max(score([frames[s + int(j)] for j in sample_indices(e - s)])
                   for s, e in window_bounds(len(frames), fps))

    src = Path("cache/fusion/features")
    df = pd.read_csv(src / "features.csv")
    val = pd.read_csv("cache/finetune/val_scores.csv").set_index("path")["score"]
    local = [p for p in val.index if (Path("cache/sample_clips") / p).is_file()]
    diffs = [abs(clip_score(Path("cache/sample_clips") / p) - val[p]) for p in local]
    parity = {"data_source": "RWF validation clips available locally", "clips": len(local),
              "max_abs_score_difference": float(max(diffs)) if diffs else None}
    print(parity, flush=True)
    rwf = df.source == "rwf"
    assert set(df.path[rwf]) <= set(val.index), "fusion RWF rows are not the validation split"
    df.loc[rwf, "pretrained"] = val.loc[df.path[rwf]].to_numpy()
    for i in df.index[~rwf]:
        df.loc[i, "pretrained"] = clip_score(Path("cache/distress/clips") / df.path[i])
    out = Path("cache/fusion/features_ft")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "features.csv", index=False)
    if not (out / "tracks").exists():
        shutil.copytree(src / "tracks", out / "tracks")
    Path("outputs/results/finetuned_parity.json").write_text(json.dumps(parity, indent=2))
    print(df.groupby(["source", "label"]).pretrained.mean())


if __name__ == "__main__":
    main()

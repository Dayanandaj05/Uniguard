"""Do locally computed features and scores match the ones the scene model was trained on?

    python scripts/scene_parity.py VIDEO [VIDEO ...] --out docs/build/scene_parity.json

Each video must be a full UCF-Crime TRAINING video under its original name. Videos on the test list are refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SAVED = [ROOT / "cache/overnight/runs/ucfseg/out/ucf_segments.npz", ROOT / "cache/overnight/runs/ucfnorm/out/ucf_normals.npz"]


def saved_features() -> dict[str, tuple[str, np.ndarray, np.ndarray]]:
    """name -> (split, VideoMAE, CLIP). Test rows keep only their split, so their features are never used."""
    out = {}
    for path in SAVED:
        data = np.load(path)
        vmae, clip, splits = data["vmae"], data["clip"], data["split"]  # read each array once
        for i, name in enumerate(data["paths"]):
            split = str(splits[i])
            out[str(name)] = (split, vmae[i], clip[i]) if split == "train" else (split, None, None)
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float32), b.astype(np.float32)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from src.experts.scene_ucf import SceneModel
    from ucf_features import read_frames

    saved, model, rows = saved_features(), SceneModel(), []
    for video in map(Path, a.videos):
        if video.name not in saved or saved[video.name][0] != "train":
            sys.exit(f"error: {video.name} is not a training video with saved features")
        _, vmae, clip = saved[video.name]
        mine_v, mine_c = model.features(read_frames(video))
        here, there = model.from_features(mine_v, mine_c), model.from_features(vmae, clip)
        rows.append({"video": video.name,
                     "videomae_cosine_min": round(float(cosine(mine_v, vmae).min()), 5),
                     "clip_cosine_min": round(float(cosine(mine_c, clip).min()), 5),
                     "logit_local": round(here[0], 3), "logit_training_features": round(there[0], 3),
                     "max_segment_logit_difference": round(float(np.abs(here[1] - there[1]).max()), 3),
                     "same_decision": bool((here[0] >= model.threshold) == (there[0] >= model.threshold))})
        print(json.dumps(rows[-1]), flush=True)
    Path(a.out).write_text(json.dumps({"data_source": "UCF-Crime training videos on this computer",
                                       "device": model.device, "threshold_logit": model.threshold, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

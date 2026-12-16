"""Check the runtime scorer against the cached Kaggle features, on VALIDATION clips only.

Needs the sample clips unzipped: `unzip sample_clips.zip -d cache`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.runtime import ViolenceScorer, read_windows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", default="cache/sample_clips")
    ap.add_argument("--run_dir", default="cache/uniguard_out")
    ap.add_argument("--out", default="outputs/results/feature_parity.json")
    a = ap.parse_args()
    run = Path(a.run_dir)
    split = pd.read_csv(run / "splits" / "rwf_split.csv").set_index("path")["split"]
    cache = np.load(run / "rwf_features" / "train.npz")
    feats, motion = cache["feats"], cache["motion"]
    row = {str(p): i for i, p in enumerate(cache["paths"])}
    scorer = ViolenceScorer(run)
    rows = []
    for path in pd.read_csv(Path(a.clips) / "sample_list.csv")["path"]:
        if split[path] != "val":
            raise SystemExit(f"{path} is not a validation clip; refusing.")
        rgb = read_windows(Path(a.clips) / path, [(0, _count(Path(a.clips) / path))])[0]
        f, m = scorer.features(rgb)
        g, n = feats[row[path]].astype(np.float32), motion[row[path]]
        f32 = f.astype(np.float32)
        cos = (f32 * g).sum(1) / (np.linalg.norm(f32, axis=1) * np.linalg.norm(g, axis=1) + 1e-9)
        rows.append({"path": path, "min_frame_cosine": float(cos.min()),
                     "motion_max_abs_diff": float(np.abs(m - n).max()),
                     "score_runtime": scorer.score(f, m)[0], "score_cached": scorer.score(feats[row[path]], n)[0]})
    diff = [abs(r["score_runtime"] - r["score_cached"]) for r in rows]
    result = {"data_source": "rwf2000_real validation sample", "n_clips": len(rows),
              "max_score_diff": max(diff), "min_frame_cosine": min(r["min_frame_cosine"] for r in rows),
              "clips": rows}
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "clips"}, indent=2))


def _count(path: Path) -> int:
    """Number of frames that actually decode."""
    import cv2

    cap, n = cv2.VideoCapture(str(path)), 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


if __name__ == "__main__":
    main()

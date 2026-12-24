"""Does the locked fight set share footage with RWF-2000's training folder? (both come from YouTube)

Mean MobileNetV2 feature of each clip, cosine against the cached features of all 1,600 training-folder clips (cosine
>= 0.95 as in scripts/rwf_duplicate_check.py). A flag means
"look closer", not proof. Reads locked videos only to compare them; no model is scored.

    python scripts/night_scfd_dups.py --out outputs/experiments/2026-12-25_locked/scfd_duplicates.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.runtime import ViolenceScorer, to_rgb224  # noqa: E402
from src.features.windows import sample_indices  # noqa: E402


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cv2

    scorer = ViolenceScorer()

    def feature(path: Path) -> np.ndarray:
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        picked = [to_rgb224(frames[i]) for i in sample_indices(len(frames))]
        return scorer.features(np.stack(picked))[0].astype(np.float32).mean(0)

    cached = np.load(ROOT / "cache/uniguard_out/rwf_features/train.npz", allow_pickle=True)  # the whole train folder
    train = unit(cached["feats"].astype(np.float32).mean(1))
    files = sorted(p for p in (ROOT / "cache/locked/scfd").rglob("*")
                   if p.parent.name.lower() in ("fight", "nofight") and p.suffix.lower() in (".mp4", ".avi", ".mpeg", ".mpg", ".mov"))
    test = unit(np.stack([feature(p) for p in files]))
    best = (test @ train.T).max(1)
    result = {"data_source": "Surveillance Camera Fight Dataset against RWF-2000 training folder (MobileNetV2 features)",
              "clips": len(files), "train_clips": len(train), "flagged_at_0.95": int((best >= 0.95).sum()),
              "flagged_clips": [files[i].name for i in np.flatnonzero(best >= 0.95)],
              "cosine_quantiles": {q: float(np.quantile(best, float(q))) for q in ("0.5", "0.9", "0.99", "1.0")}}
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

"""Do the violence heatmaps point at what the model used? (mission S7)

    python scripts/mission_faithfulness.py --clips DIR_WITH_Fight_CLIPS --weights weights/mission/violence --out FILE

For each fight clip the model flags: hide the hottest fifth of the picture (in every frame), then instead hide a random
rectangle of the same area (mean of 3), and compare how far the score's log-odds fall.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experts.violence_videomae import VideoMAEScorer, read_frames  # noqa: E402

SHARE, SEED = 0.2, 42


def logit(p: float) -> float:
    p = min(max(p, 1e-7), 1 - 1e-7)
    return float(np.log(p / (1 - p)))


def hide(frames: list[np.ndarray], masks: np.ndarray) -> list[np.ndarray]:
    """Frames with each mask (224 x 224) filled with that frame's mean colour."""
    out = []
    for frame, mask in zip(frames, masks):
        g = frame.copy()
        big = cv2.resize(mask.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        g[big] = frame.reshape(-1, 3).mean(0).astype(np.uint8)
        out.append(g)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True, type=Path)
    ap.add_argument("--weights", default="weights/mission/violence")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    model = VideoMAEScorer(a.weights, a.device)
    rng = np.random.default_rng(SEED)
    videos = sorted(a.clips.rglob("*.avi"))
    videos = [videos[i] for i in rng.permutation(len(videos))]
    rows = []
    for video in videos:
        if len(rows) >= a.n:
            break
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frames = read_frames(video, 0, n)
        base = model(frames)[0]
        if base < 0.5:
            continue  # nothing was flagged, so there is nothing to explain
        heat = model.heat(frames)
        hot = heat >= np.quantile(heat, 1 - SHARE, axis=(1, 2), keepdims=True)
        hot &= heat > 0
        area = float(hot.mean())
        side = int(round(224 * np.sqrt(area)))
        random_drop = []
        for _ in range(3):
            x, y = rng.integers(0, 224 - side + 1, 2)
            mask = np.zeros((16, 224, 224), bool)
            mask[:, y:y + side, x:x + side] = True
            random_drop.append(logit(base) - logit(model(hide(frames, mask))[0]))
        rows.append({"clip": video.name, "score": base, "area": area,
                     "drop_hot": logit(base) - logit(model(hide(frames, hot))[0]),
                     "drop_random": float(np.mean(random_drop))})
        print(len(rows), rows[-1]["drop_hot"], rows[-1]["drop_random"], flush=True)
        a.out.with_suffix(".partial.json").write_text(json.dumps(rows))  # a hang loses nothing measured
    hot = np.array([r["drop_hot"] for r in rows])
    rand = np.array([r["drop_random"] for r in rows])
    boot = rng.choice(len(rows), (2000, len(rows)))
    difference = (hot - rand)[boot].mean(1)
    result = {"data_source": f"fight clips under {a.clips.name} (RWF-2000 training folder: the model was trained on them)",
              "clips": len(rows), "median_drop_hot": float(np.median(hot)), "median_drop_random": float(np.median(rand)),
              "mean_difference": float((hot - rand).mean()),
              "ci95": [float(np.quantile(difference, 0.025)), float(np.quantile(difference, 0.975))],
              "share_hot_above_random": float((hot > rand).mean()), "per_clip": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print({k: v for k, v in result.items() if k != "per_clip"})


if __name__ == "__main__":
    main()

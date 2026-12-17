"""Deletion test for the CATA explanations (Kaggle job; RWF validation fights the model calls fights).

Frames: replace the 3 highest-attention frames with a neighbouring kept frame, against 3 random frames.
Regions: grey out the top 20% of each frame's Grad-CAM, against a random rectangle of the same area.
The measure is the drop in the violence logit. A faithful explanation should drop it more than chance.
The official RWF test folder is not read.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_rwf import MEAN, motion_energy
from src.models.cata import load_cata, score
from src.xai.gradcam import gradcam

FRAMES, AREA, DRAWS = 3, 0.2, 5


def logit(p: float) -> float:
    p = min(max(p, 1e-7), 1 - 1e-7)
    return float(np.log(p / (1 - p)))


def drop_frames(clip: np.ndarray, gone: np.ndarray) -> np.ndarray:
    """Replace the `gone` frames with the nearest frame that is kept."""
    kept = [i for i in range(len(clip)) if i not in set(gone.tolist())]
    return np.stack([clip[i if i in kept else min(kept, key=lambda k: abs(k - i))] for i in range(len(clip))])


def top_region(cam: np.ndarray, size: tuple[int, int], area: float = AREA) -> np.ndarray:
    """Boolean [H, W] mask of the hottest `area` share of one heatmap."""
    big = cv2.resize(cam.astype(np.float32), size[::-1])
    cut = np.sort(big.ravel())[::-1][int(area * big.size) - 1]
    mask = big >= cut
    if mask.sum() > area * big.size * 1.05:  # flat map: keep the area equal to the random rectangle
        idx = np.flatnonzero(mask)[: int(area * big.size)]
        mask = np.zeros(big.size, bool)
        mask[idx] = True
        mask = mask.reshape(big.shape)
    return mask


def random_region(rng: np.random.Generator, size: tuple[int, int], area: float = AREA) -> np.ndarray:
    h, w = size
    rh = int(rng.integers(int(area * h) + 1, h + 1))
    rw = min(w, max(1, int(round(area * h * w / rh))))
    y, x = int(rng.integers(0, h - rh + 1)), int(rng.integers(0, w - rw + 1))
    mask = np.zeros(size, bool)
    mask[y:y + rh, x:x + rw] = True
    return mask


def grey(clip: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    out = clip.copy()
    fill = (MEAN * 255).astype(np.uint8)
    for frame, mask in zip(out, masks):
        frame[mask] = fill
    return out


def paired(top: np.ndarray, random: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """Mean drops and a bootstrap 95% interval of their difference."""
    diff = top - random
    boot = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
    return {"top_drop": float(top.mean()), "random_drop": float(random.mean()), "difference": float(diff.mean()),
            "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975))}


def main() -> None:
    from train_cata import load_small, rwf_items

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    a = ap.parse_args()
    archive = next(p for p in sorted(Path("/kaggle/input").rglob("out.zip")) if "cata.pt" in zipfile.ZipFile(p).namelist())
    model = load_cata(zipfile.ZipFile(archive).extract("cata.pt", "/kaggle/temp/w"))
    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
    assert len(roots) == 1, roots

    def value(clip: np.ndarray) -> float:
        return logit(score(model, clip, motion_energy(clip))[0])

    rng = np.random.default_rng(42)
    rows = []
    for path, label in rwf_items(Path(a.split_csv), roots[0])["val"]:
        if label != 1:
            continue
        clip = load_small(path)
        p, attention = score(model, clip, motion_energy(clip))
        if p < 0.5:
            continue
        base = logit(p)
        cams = gradcam(model.backbone, [(model.head, 0.0, 1.0)], clip, motion_energy(clip))
        top_frames = base - value(drop_frames(clip, np.argsort(attention)[-FRAMES:]))
        random_frames = base - np.mean([value(drop_frames(clip, rng.choice(16, FRAMES, replace=False)))
                                        for _ in range(DRAWS)])
        size = clip.shape[1:3]
        top_area = base - value(grey(clip, [top_region(c, size) for c in cams]))
        random_area = base - np.mean([value(grey(clip, [random_region(rng, size)] * len(clip)))
                                      for _ in range(DRAWS)])
        rows.append((top_frames, random_frames, top_area, random_area))
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    r = np.array(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"data_source": "RWF-2000 validation split, fight clips scored >= 0.5", "clips": len(r),
              "measure": "drop in violence logit", "frames_top3_attention": paired(r[:, 0], r[:, 1], rng),
              "region_top20_gradcam": paired(r[:, 2], r[:, 3], rng)}
    (out / "faithfulness.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

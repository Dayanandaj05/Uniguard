"""Are RWF-2000 test (official val) clips near-duplicates of training clips?

Runs on Kaggle (the videos are only there):
    python scripts/kaggle_job.py --user dayanandaj --name rwf-dupcheck --datasets vulamnguyen/rwf2000 \
        -- scripts/rwf_duplicate_check.py

Rule, fixed before running: a pair is a near-duplicate if the mean MobileNetV2 feature cosine is >= 0.95 AND the
median Hamming distance between 64-bit dHashes of 8 aligned frames is <= 8 bits. The 5 nearest train clips by
cosine are checked per query. Baseline: the same test for train clips against train clips of OTHER source groups
(group = file name minus the last _<digits>), which shows how often the split by group already leaves duplicates.
If more than 5% of test clips have a near-duplicate in train, the test numbers are reported on the clean subset too.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

COS_MIN, HASH_MAX, TOPK, FRAMES = 0.95, 8, 5, 8


def group_of(name: str) -> str:
    """Source group: file name without extension and the last _<digits>."""
    return re.sub(r"_\d+$", "", Path(name).stem)


def is_near_duplicate(cosine: float, median_hash_distance: float) -> bool:
    return cosine >= COS_MIN and median_hash_distance <= HASH_MAX


def nearest_duplicates(q_feat: np.ndarray, r_feat: np.ndarray, q_hash: np.ndarray, r_hash: np.ndarray,
                       q_group: list[str] | None = None, r_group: list[str] | None = None) -> list[dict]:
    """For each query, the best candidate among its TOPK cosine neighbours that satisfies the rule (or the nearest).

    Features are L2-normalised [n, d]; hashes are bool [n, FRAMES, 64]. When groups are given, candidates from the
    query's own group are skipped (used for the train-vs-train baseline).
    """
    sims = q_feat @ r_feat.T
    out = []
    for i in range(len(q_feat)):
        order = np.argsort(-sims[i])
        if q_group is not None:
            order = np.array([j for j in order if r_group[j] != q_group[i]], dtype=int)
        best = None
        for j in order[:TOPK]:
            med = float(np.median((q_hash[i] != r_hash[j]).sum(axis=1)))
            cand = {"neighbour": int(j), "cosine": float(sims[i, j]), "median_hash_distance": med,
                    "near_duplicate": is_near_duplicate(float(sims[i, j]), med)}
            if best is None or (cand["near_duplicate"] and not best["near_duplicate"]):
                best = cand
            if cand["near_duplicate"]:
                break
        out.append(best)
    return out


def dhash(gray_9x8: np.ndarray) -> np.ndarray:
    """64-bit difference hash of a 8-row, 9-column grayscale image."""
    return (gray_9x8[:, 1:] > gray_9x8[:, :-1]).reshape(-1)


def clip_signature(video: Path, extractor) -> tuple[np.ndarray, np.ndarray]:
    """(mean L2-normalised MobileNetV2 feature [1280], dHashes [FRAMES, 64]) from FRAMES aligned frames."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise ValueError(f"no frames in {video}")
    picks = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, FRAMES)]
    hashes = np.stack([dhash(cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32))
                       for p in picks])
    feat = extractor([cv2.cvtColor(cv2.resize(p, (224, 224)), cv2.COLOR_BGR2RGB) for p in picks])
    return feat, hashes


def make_extractor(device: str):
    import torch
    import torchvision

    net = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1).features.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(frames: list[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().to(device) / 255.0
        v = net((x - mean) / std).mean(dim=(2, 3)).mean(dim=0)
        return (v / v.norm()).cpu().numpy()

    return extract


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many clips per class and split")
    a = ap.parse_args()
    import torch

    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
    assert len(roots) == 1, roots
    root = roots[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = make_extractor(device)

    def collect(split: str) -> list[Path]:
        vids = []
        for c in ("Fight", "NonFight"):
            v = sorted((root / split / c).glob("*.avi"))
            vids += v[:a.limit] if a.limit else v
        return vids

    sets, failed = {}, []
    for split in ("train", "val"):
        feats, hashes, names = [], [], []
        for v in collect(split):
            try:
                f, h = clip_signature(v, extractor)
            except Exception as exc:  # an unreadable clip is reported, not silently dropped
                failed.append({"path": str(v.relative_to(root)), "error": repr(exc)})
                continue
            feats.append(f), hashes.append(h), names.append(f"{v.parent.name}/{v.name}")
        sets[split] = (np.stack(feats), np.stack(hashes), names)
        print(split, len(names), flush=True)

    tf, th, tn = sets["train"]
    vf, vh, vn = sets["val"]
    test = nearest_duplicates(vf, tf, vh, th)
    base = nearest_duplicates(tf, tf, th, th, [group_of(n) for n in tn], [group_of(n) for n in tn])
    flagged = [{"test_clip": vn[i], "train_clip": tn[r["neighbour"]], "cosine": r["cosine"],
                "median_hash_distance": r["median_hash_distance"]} for i, r in enumerate(test) if r["near_duplicate"]]
    summary = {
        "data_source": "RWF-2000 video: official val folder (test) vs train folder, MobileNetV2 cosine + dHash",
        "rule": {"cosine_min": COS_MIN, "median_hash_distance_max": HASH_MAX, "frames": FRAMES, "topk": TOPK},
        "n_train": len(tn), "n_test": len(vn), "failed": failed, "smoke_limit": a.limit,
        "test_with_near_duplicate": len(flagged), "test_fraction": len(flagged) / max(len(vn), 1),
        "baseline_train_other_group_fraction": float(np.mean([r["near_duplicate"] for r in base])),
        "test_nearest_cosine_quantiles": {str(q): float(np.quantile([r["cosine"] for r in test], q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "train_other_group_nearest_cosine_quantiles": {str(q): float(np.quantile([r["cosine"] for r in base], q)) for q in (0.5, 0.9, 0.99, 1.0)},
        "flagged": flagged,
        "decision": "test numbers must also be reported on the clean subset" if len(flagged) / max(len(vn), 1) > 0.05 else "no material leak by this check",
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rwf_duplicate_check.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "flagged"}, indent=2))


if __name__ == "__main__":
    main()

"""Compare per-person model variants by 5-fold cross-validation over the UCF TRAINING videos only.

Score of a video = its highest single-person P(not normal), as the live alert uses it. Metric = recall
on suspicious videos at 5% false alarms on normal videos, from out-of-fold scores, averaged over seeds.
Rule, fixed before running: adopt a variant only if it beats the current design by at least 0.07.
The test videos are not read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.person_crime import PersonCrime

VARIANTS = {  # name: (binary labels, hidden units, top-k person clips, epochs)
    "current": (False, 128, 3, 30),
    "binary": (True, 128, 3, 30),
    "binary_top1": (True, 128, 1, 30),
    "binary_top8": (True, 128, 8, 30),
    "binary_small": (True, 32, 3, 30),
    "six_small": (False, 32, 3, 30),
}
SEEDS = (0, 1)


def fit(x: torch.Tensor, mask: torch.Tensor, y: np.ndarray, train: np.ndarray, spec: tuple, seed: int,
        device: str) -> PersonCrime:
    """Train on the `train` videos from their video-level labels."""
    binary, hidden, k, epochs = spec
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    labels = (y > 0).astype(int) if binary else y
    n_classes = int(labels.max()) + 1
    model = PersonCrime(n_classes, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    train = np.array([i for i in train if mask[i].any()])
    weight = torch.tensor(len(train) / (n_classes * np.bincount(labels[train], minlength=n_classes)),
                          dtype=torch.float32, device=device)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), 16):
            batch = order[start:start + 16]
            clips = torch.cat([x[i][mask[i]] for i in batch]).float().to(device)
            probs = torch.softmax(model(clips), -1).split([int(mask[i].sum()) for i in batch])
            loss = 0.0
            for i, p in zip(batch, probs):
                top = p.topk(min(k, len(p)), dim=0).values.mean(0)
                top = torch.cat([p[:, :1].min(0).values, top[1:]])  # "normal" needs everyone normal
                loss = loss - weight[labels[i]] * torch.log(top[labels[i]] / top.sum() + 1e-8)
            opt.zero_grad()
            (loss / len(batch)).backward()
            opt.step()
    return model.eval()


def run(x: torch.Tensor, mask: torch.Tensor, y: np.ndarray, train: np.ndarray, test: np.ndarray,
        spec: tuple, seed: int, device: str) -> np.ndarray:
    """Train on `train` videos; return the max-person score of each `test` video."""
    model = fit(x, mask, y, train, spec, seed, device)
    with torch.no_grad():
        return np.array([float(1 - torch.softmax(model(x[i][mask[i]].float().to(device)), -1)[:, 0].min())
                         if mask[i].any() else 0.0 for i in test])


def recall_at_5(scores: np.ndarray, positive: np.ndarray) -> float:
    ordered = np.sort(scores[~positive])[::-1]
    return float((scores[positive] > ordered[int(0.05 * len(ordered))]).mean())


def main() -> None:
    d = np.load("cache/person/ucf_person.npz")
    keep = np.flatnonzero(d["split"] == "train")
    y = d["labels"][keep]
    x = torch.from_numpy(d["feats"][keep].reshape(len(keep), -1, 16, 1280))
    mask = torch.from_numpy(d["mask"][keep].reshape(len(keep), -1))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    report: dict = {"data_source": "UCF-Crime training videos, 5-fold cross-validation",
                    "videos": len(y), "suspicious": int((y > 0).sum()), "variants": {}}
    out = Path("outputs/results/person_model_compare.json")
    if out.is_file():  # resume: keep finished variants
        report = json.loads(out.read_text())
    for name, spec in VARIANTS.items():
        if name in report["variants"]:
            continue
        rows = []
        for seed in SEEDS:
            oof = np.zeros(len(y))
            for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(y, y):
                oof[test] = run(x, mask, y, train, test, spec, seed, device)
                if device == "mps":  # variable batch sizes otherwise pile up cached memory
                    torch.mps.empty_cache()
            rows.append((recall_at_5(oof, y > 0), float(roc_auc_score(y > 0, oof))))
        report["variants"][name] = {"recall_at_5": float(np.mean([r for r, _ in rows])),
                                    "auc": float(np.mean([a for _, a in rows])),
                                    "recall_by_seed": [r for r, _ in rows]}
        print(name, report["variants"][name], flush=True)
        out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""E3 and E7 on the UCF-Crime subset: multiple-instance head over 32 segments per video.

A video's score for a class is the mean of its 3 highest segment logits. Epochs are chosen on a
part of the training videos; the authors' test list is evaluated once (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split


class MILHead(torch.nn.Module):
    def __init__(self, classes: int, d: int = 1280) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(d, 256), torch.nn.ReLU(),
                                       torch.nn.Dropout(0.5), torch.nn.Linear(256, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 32, D] -> video logits [B, C]."""
        return self.net(x).topk(3, dim=1).values.mean(1)


def fit(X: torch.Tensor, y: torch.Tensor, tr: np.ndarray, va: np.ndarray, classes: int, seed: int,
        epochs: int = 60) -> tuple[MILHead, float]:
    """Train and keep the epoch with the best validation macro-F1."""
    torch.manual_seed(seed)
    model = MILHead(classes, X.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    counts = torch.bincount(y[tr], minlength=classes).clamp(min=1).float()
    loss_fn = torch.nn.CrossEntropyLoss(weight=counts.sum() / (classes * counts))
    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        for batch in np.array_split(np.random.default_rng(seed + _).permutation(tr), max(1, len(tr) // 32)):
            opt.zero_grad()
            loss_fn(model(X[batch]), y[batch]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            f1 = f1_score(y[va], model(X[va]).argmax(1), average="macro")
        if f1 > best:
            best, state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model.eval(), float(best)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True, nargs="+", help="one or more feature .npz files")
    ap.add_argument("--out", default="outputs/results/e3_ucf.json")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: the test videos are evaluated once.")
    parts = [np.load(f) for f in a.features]
    z = {k: np.concatenate([p[k] for p in parts]) for k in ("paths", "split", "labels", "feats", "videomae")}
    z["classes"] = parts[0]["classes"]
    missing = [str(c) for i, c in enumerate(z["classes"]) if not ((z["split"] == "train") & (z["labels"] == i)).any()]
    if missing:
        raise SystemExit(f"no training videos for {missing}; not evaluating on test.")
    classes = [str(c) for c in z["classes"]]
    X, y = torch.from_numpy(z["feats"].astype(np.float32)), torch.from_numpy(z["labels"]).long()
    train, test = np.where(z["split"] == "train")[0], np.where(z["split"] == "test")[0]
    tr, va = train_test_split(train, test_size=0.2, stratify=z["labels"][train], random_state=42)
    runs, probs = [], []
    for seed in (0, 1, 2):
        model, val_f1 = fit(X, y, tr, va, len(classes), seed)
        with torch.no_grad():
            probs.append(model(X[test]).softmax(1).numpy())
        runs.append({"seed": seed, "val_macro_f1": val_f1})
        Path("cache/mil").mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), f"cache/mil/mil_seed{seed}.pt")
    p, yt = np.mean(probs, axis=0), y[test].numpy()
    pred = p.argmax(1)
    result = {"data_source": "UCF-Crime subset, authors' anomaly test list (video-level labels)",
              "classes": classes, "n_train": len(tr), "n_val": len(va), "n_test": len(test), "seeds": runs,
              "test_counts": {c: int((yt == i).sum()) for i, c in enumerate(classes)},
              "test_accuracy": float((pred == yt).mean()),
              "test_macro_f1": float(f1_score(yt, pred, average="macro")),
              "per_class": {c: {"f1": float(f1_score(yt == i, pred == i)),
                                "auc_one_vs_rest": float(roc_auc_score(yt == i, p[:, i]))}
                            for i, c in enumerate(classes)},
              "anomaly_vs_normal_auc": float(roc_auc_score(yt != 0, 1 - p[:, 0]))}
    fight = np.isin(yt, [0, classes.index("Fighting")])
    vmae = np.sort(z["videomae"][test], axis=1)[:, -3:].mean(1)  # same top-3 rule as the head
    result["e7_rwf_videomae_fighting_vs_normal"] = {
        "auc": float(roc_auc_score(yt[fight] != 0, vmae[fight])), "n": int(fight.sum()),
        "note": "Model trained on RWF-2000 only; scored on 1/32-video segments, not 5 s windows."}
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Paper 3: per-person CNN-LSTM for suspicious activity, trained from video-level labels.

A video's class score is the mean of its 3 highest person-clip probabilities for that class, so the
model learns which people carry the label without per-person annotation. Validation is 20% of the
training videos; the threshold for "suspicious" is set there (5% false alarms on normal videos).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split


class PersonCrime(torch.nn.Module):
    """BiLSTM over 16 per-frame features of one person."""

    def __init__(self, classes: int = 6, dim: int = 1280, hidden: int = 128) -> None:
        super().__init__()
        self.drop = torch.nn.Dropout(0.5)
        self.lstm = torch.nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.out = torch.nn.Linear(hidden * 2, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.drop(x))
        return self.out(self.drop(h.mean(1)))


def video_probs(model: PersonCrime, feats: torch.Tensor, mask: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Class scores of one video from its person clips [n, 16, 1280]; all-normal if nobody was found."""
    if not mask.any():
        out = torch.zeros(model.out.out_features)
        out[0] = 1.0
        return out
    p = torch.softmax(model(feats[mask].float()), -1)
    top = p.topk(min(k, len(p)), dim=0).values.mean(0)
    # "normal" needs everyone to look normal
    top = torch.cat([p[:, :1].min(0).values, top[1:]])
    return top / top.sum()


def suspicious(p: np.ndarray) -> np.ndarray:
    return 1.0 - p[:, 0]


def threshold_for_false_alarms(scores: np.ndarray, labels: np.ndarray, rate: float = 0.05) -> float:
    return float(np.quantile(scores[labels == 0], 1 - rate))


def evaluate(p: np.ndarray, y: np.ndarray, threshold: float, classes: list[str]) -> dict:
    hit = suspicious(p) >= threshold
    pred = p.argmax(1)
    return {"n": {c: int((y == i).sum()) for i, c in enumerate(classes)},
            "suspicious_auc": float(roc_auc_score(y > 0, suspicious(p))),
            "recall_at_threshold": float(hit[y > 0].mean()), "false_alarm_rate": float(hit[y == 0].mean()),
            "six_class_accuracy": float((pred == y).mean()),
            "six_class_macro_f1": float(f1_score(y, pred, average="macro", labels=range(len(classes)),
                                                 zero_division=0)),
            "confusion": confusion_matrix(y, pred, labels=range(len(classes))).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--weights", default="weights/person_crime.pt")
    ap.add_argument("--out", default="outputs/results/e4_person_crime.json")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; the test list has been scored. Choose a new --out and report it.")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    d = np.load(a.features)
    classes = [str(c) for c in d["classes"]]
    y = d["labels"]
    feats = torch.from_numpy(d["feats"].reshape(len(y), -1, 16, 1280))
    mask = torch.from_numpy(d["mask"].reshape(len(y), -1))
    train_all = np.flatnonzero(d["split"] == "train")
    test = np.flatnonzero(d["split"] == "test")
    train, val = train_test_split(train_all, test_size=0.2, stratify=y[train_all], random_state=42)
    train = [i for i in train if mask[i].any()]
    counts = np.bincount(y[train], minlength=len(classes))
    assert (counts > 0).all(), f"empty training class: {dict(zip(classes, counts))}"
    weight = torch.tensor(len(train) / (len(classes) * counts), dtype=torch.float32)

    model = PersonCrime(len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

    def predict(ids) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            return np.stack([video_probs(model, feats[i], mask[i]).numpy() for i in ids])

    best, state, history = -1.0, None, []
    for epoch in range(a.epochs):
        model.train()
        order = np.random.permutation(train)
        total = 0.0
        for start in range(0, len(order), 16):
            opt.zero_grad()
            batch = order[start:start + 16]
            loss = 0.0
            for i in batch:
                p = video_probs(model, feats[i], mask[i])
                loss = loss - weight[y[i]] * torch.log(p[y[i]] + 1e-8)
            (loss / len(batch)).backward()
            opt.step()
            total += float(loss.detach())
        pv = predict(val)
        auc = float(roc_auc_score(y[val] > 0, suspicious(pv)))
        history.append({"epoch": epoch, "loss": total / len(train), "val_suspicious_auc": auc})
        print(history[-1], flush=True)
        if auc > best:
            best, state = auc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    pv = predict(val)
    threshold = threshold_for_false_alarms(suspicious(pv), y[val])
    Path(a.weights).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": state, "classes": classes, "threshold": threshold}, a.weights)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"data_source": "UCF-Crime subset, per-person crops; authors' test list",
         "train_videos": len(train), "val_videos": len(val), "threshold": threshold,
         "val": evaluate(pv, y[val], threshold, classes),
         "test": evaluate(predict(test), y[test], threshold, classes), "history": history}, indent=2))


if __name__ == "__main__":
    main()

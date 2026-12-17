"""Train the emotion cue on FER-2013 (Kaggle dataset msambare/fer2013; research use).

10% of the train folder picks the epoch; the test folder is scored once at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experts.emotion import CLASSES, build_model, prepare


def load(folder: Path) -> tuple[torch.Tensor, torch.Tensor]:
    X, y = [], []
    for i, c in enumerate(CLASSES):
        for f in sorted((folder / c).glob("*.jpg")):
            X.append(prepare(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))[0])
            y.append(i)
    return torch.stack(X), torch.tensor(y)


@torch.no_grad()
def predict(model: torch.nn.Module, X: torch.Tensor, device: str) -> np.ndarray:
    model.eval()
    return np.concatenate([model(X[i:i + 256, None].repeat(1, 3, 1, 1).to(device)).argmax(1).cpu().numpy()
                           for i in range(0, len(X), 256)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/happy")})
    assert len(roots) == 1, roots
    X, y = load(roots[0] / "train")
    Xt, yt = load(roots[0] / "test")
    tr, va = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=42)
    model = build_model()
    pretrained = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.features.load_state_dict(pretrained.features.state_dict())
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * (len(tr) // 128))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best, history = 0.0, []
    for epoch in range(a.epochs):
        model.train()
        order = np.random.default_rng(epoch).permutation(tr)
        for k in range(len(tr) // 128):
            idx = order[k * 128:(k + 1) * 128]
            x = X[idx, None].repeat(1, 3, 1, 1).to(device)
            if np.random.rand() < 0.5:
                x = x.flip(-1)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y[idx].to(device), label_smoothing=0.1).backward()
            opt.step()
            sched.step()
        acc = float(accuracy_score(y[va], predict(model, X[va], device)))
        history.append(acc)
        print(epoch, round(acc, 4), flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out / "emotion_mobilenetv2.pt")
    model.load_state_dict(torch.load(out / "emotion_mobilenetv2.pt"))
    pred = predict(model, Xt, device)
    (out / "emotion_fer2013.json").write_text(json.dumps(
        {"data_source": "FER-2013 (msambare/fer2013), official test folder", "n_train": len(tr), "n_val": len(va),
         "n_test": len(yt), "val_accuracy": history, "test_accuracy": float(accuracy_score(yt, pred)),
         "test_macro_f1": float(f1_score(yt, pred, average="macro"))}, indent=2))


if __name__ == "__main__":
    main()

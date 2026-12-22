"""Stage 4: normal vs suspicious on the UCF-Crime subset with multiple-instance learning (local CPU).

    python scripts/overnight/ucf_mil.py cv      # grouped 5-fold, 3 seeds, choose the candidate and threshold
    (commit configs/prereg_ucf.json)
    python scripts/overnight/ucf_mil.py test    # ONE read of the authors' test list; refuses a second run

Fixed before any result: candidates are scene MIL on VideoMAE / CLIP / both segment features with top-3 or
attention pooling, person MIL on the cached per-person crop features, and the mean of logits of the best scene and
the person candidate. Highest out-of-fold balanced accuracy wins; threshold = best out-of-fold balanced accuracy.
The test score is the mean of the 15 fold models (5 folds x 3 seeds). Removed: Normal_Videos267 from train (same
features as a test video), Assault050 and Robbery138 (one video, two labels), Normal 937 from test (copy of 936).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEGMENTS = Path("cache/overnight/runs/ucfseg/out/ucf_segments.npz")
NORMALS = Path("cache/overnight/runs/ucfnorm/out/ucf_normals.npz")  # training normals, extracted separately
PERSON = Path("cache/person/ucf_person.npz")
OUT, CKPT = Path("outputs/overnight"), Path("cache/overnight/ucf_mil")
PREREG = Path("configs/prereg_ucf.json")


def number(name: str) -> tuple[str, int]:
    m = re.match(r"([A-Za-z_]+?)_?(\d+)", name)
    return (m.group(1).rstrip("_"), int(m.group(2))) if m else (name, -1)


def dropped(name: str, split: str) -> bool:
    kind, n = number(name)
    if split == "train":
        return (kind == "Normal_Videos" and n == 267) or (kind, n) in {("Assault", 50), ("Robbery", 138)}
    return kind.startswith("Normal_Videos") and n == 937


def load() -> dict:
    a, b, p = np.load(SEGMENTS), np.load(NORMALS), np.load(PERSON)
    s = {k: np.concatenate([a[k], b[k]]) for k in ("paths", "split", "labels", "vmae", "clip")}
    person = {str(n): i for i, n in enumerate(p["paths"])}
    keep = [i for i, n in enumerate(s["paths"]) if not dropped(str(n), str(s["split"][i])) and str(n) in person]
    j = [person[str(s["paths"][i])] for i in keep]
    crops = p["feats"][j].astype(np.float32)  # [V, 8 clips, 3 people, 16, 1280]
    unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)
    vmae, clip = unit(s["vmae"][keep].astype(np.float32)), unit(s["clip"][keep].astype(np.float32))
    n = len(keep)
    return {"names": s["paths"][keep].astype(str), "split": s["split"][keep].astype(str),
            "y": (s["labels"][keep] > 0).astype(np.int64), "cls": s["labels"][keep],
            "x": {"vmae": vmae, "clip": clip, "both": np.concatenate([vmae, clip], -1),
                  "person": np.concatenate([crops.mean(3), crops.std(3)], -1).reshape(n, 24, -1)},
            "mask": {"person": p["mask"][j].reshape(n, -1), "scene": np.ones((n, s["vmae"].shape[1]), bool)}}


class MIL(torch.nn.Module):
    def __init__(self, dim: int, pool: str) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Dropout(0.3), torch.nn.Linear(dim, 128),
                                        torch.nn.ReLU(), torch.nn.Dropout(0.5))
        self.out, self.att, self.pool = torch.nn.Linear(128, 1), torch.nn.Linear(128, 1), pool

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        empty = ~mask.any(1)
        if self.pool == "attn":
            w = torch.softmax(self.att(h).squeeze(-1).masked_fill(~mask, -1e9), 1)
            logit = self.out((w.unsqueeze(-1) * h).sum(1)).squeeze(-1)
        else:
            s = self.out(h).squeeze(-1).masked_fill(~mask, -1e9)
            top = s.topk(3, 1).values
            logit = torch.where(top > -1e8, top, torch.zeros_like(top)).sum(1) / (top > -1e8).sum(1).clamp(min=1)
        return torch.where(empty, torch.full_like(logit, -4.0), logit)  # nobody found: looks normal


def fit(x: np.ndarray, mask: np.ndarray, y: np.ndarray, idx: np.ndarray, pool: str, seed: int) -> MIL:
    torch.manual_seed(seed)
    model = MIL(x.shape[-1], pool)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    xt, mt, yt = torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(y).float()
    weight = torch.tensor((y[idx] == 0).sum() / max((y[idx] == 1).sum(), 1), dtype=torch.float32)
    rng = np.random.default_rng(seed)
    for _ in range(30):
        model.train()
        order = rng.permutation(idx)
        for a in range(0, len(order), 32):
            b = order[a:a + 32]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xt[b], mt[b]), yt[b], pos_weight=weight)
            opt.zero_grad(), loss.backward(), opt.step()
    return model.eval()


@torch.no_grad()
def logits(model: MIL, x: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return model(torch.from_numpy(x[idx]), torch.from_numpy(mask[idx])).numpy()


def balanced(y: np.ndarray, s: np.ndarray, t: float) -> float:
    return float(((s[y == 1] >= t).mean() + (s[y == 0] < t).mean()) / 2)


def best_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    u = np.unique(s)
    cuts = (u[1:] + u[:-1]) / 2
    scores = [balanced(y, s, t) for t in cuts]
    return float(cuts[int(np.argmax(scores))]), float(max(scores))


def report(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    hit = s >= t
    tp, fn = int((hit & (y == 1)).sum()), int((~hit & (y == 1)).sum())
    fp, tn = int((hit & (y == 0)).sum()), int((~hit & (y == 0)).sum())
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boot.append(balanced(y[i], s[i], t))
    rec, pre = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    return {"n": len(y), "accuracy": (tp + tn) / len(y), "balanced_accuracy": balanced(y, s, t), "recall": rec,
            "precision": pre, "f1": 2 * pre * rec / max(pre + rec, 1e-9), "auc": float(roc_auc_score(y, s)),
            "false_alarm_rate": fp / max(fp + tn, 1), "confusion": [[tn, fp], [fn, tp]], "threshold": t,
            "majority_baseline_accuracy": float(max(y.mean(), 1 - y.mean())),
            "balanced_accuracy_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def mask_of(d: dict, kind: str) -> np.ndarray:
    return d["mask"]["person" if kind == "person" else "scene"]


def cv() -> None:
    d = load()
    train = np.flatnonzero(d["split"] == "train")
    y = d["y"]
    counts = np.bincount(y[train], minlength=2)
    print("train normal / anomalous:", counts.tolist(), flush=True)
    assert counts.min() >= 150, "a class is missing or incomplete"
    oof: dict[str, np.ndarray] = {}
    candidates = [(k, p) for k in ("vmae", "clip", "both") for p in ("topk", "attn")] + [("person", "topk")]
    CKPT.mkdir(parents=True, exist_ok=True)
    for kind, pool in candidates:
        name, total = f"{kind}_{pool}", np.zeros(len(y))
        states = []
        for seed in (0, 1, 2):
            for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, d["cls"][train]):
                m = fit(d["x"][kind], mask_of(d, kind), y, train[a], pool, seed)
                total[train[b]] += logits(m, d["x"][kind], mask_of(d, kind), train[b]) / 3
                states.append(m.state_dict())
        torch.save(states, CKPT / f"{name}.pt")
        oof[name] = total
        print(name, round(best_threshold(y[train], total[train])[1], 4), flush=True)
    score = lambda n: best_threshold(y[train], oof[n][train])[1]
    scene = max((n for n in oof if not n.startswith("person")), key=score)
    oof[f"{scene}+person"] = (oof[scene] + oof["person_topk"]) / 2
    chosen = max(oof, key=score)
    t = best_threshold(y[train], oof[chosen][train])[0]
    result = {"data_source": "UCF-Crime subset, training videos only, out-of-fold", "chosen": chosen, "threshold": t,
              "out_of_fold": report(y[train], oof[chosen][train], t),
              "all_candidates_balanced_accuracy": {n: score(n) for n in oof}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ucf_cv.json").write_text(json.dumps(result, indent=2))
    PREREG.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M"), "chosen": chosen, "threshold": t,
                                  "test_score": "mean of 15 fold-model logits per component",
                                  "out_of_fold_balanced_accuracy": score(chosen),
                                  "earlier_test_reads": "at least 2 (e4_person_crime, e4_person_live_threshold)"},
                                 indent=2))
    print(json.dumps(result["out_of_fold"], indent=1))


def test() -> None:
    target = OUT / "ucf_test.json"
    if target.exists():
        sys.exit("the test list has already been scored tonight")
    pre = json.loads(PREREG.read_text())
    d = load()
    idx = np.flatnonzero(d["split"] == "test")
    parts = []
    for name in pre["chosen"].split("+"):
        name = "person_topk" if name == "person" else name
        kind, pool = name.rsplit("_", 1)
        models = []
        for state in torch.load(CKPT / f"{name}.pt", weights_only=True):
            m = MIL(d["x"][kind].shape[-1], pool)
            m.load_state_dict(state)
            models.append(m.eval())
        parts.append(np.mean([logits(m, d["x"][kind], mask_of(d, kind), idx) for m in models], 0))
    s, y = np.mean(parts, 0), d["y"][idx]
    result = {"data_source": "UCF-Crime authors' anomaly test list, chosen classes", "chosen": pre["chosen"],
              **report(y, s, pre["threshold"])}
    target.write_text(json.dumps(result, indent=2))
    np.savez(CKPT / "test_scores.npz", names=d["names"][idx], y=y, s=s)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["cv", "test"])
    {"cv": cv, "test": test}[ap.parse_args().stage]()

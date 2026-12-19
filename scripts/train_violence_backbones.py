"""E5: BiLSTM violence heads on frozen DINOv2 / CLIP features, judged on OUR validation split only.

Reads `train.npz` (official train: our train + validation clips; never `test.npz`), the features written by
`scripts/extract_backbone_features.py` and `rwf_split.csv`. Writes JSON to a dated folder under outputs/experiments/.

Adoption rule (fixed in the commit before any result exists, docs/IMPROVE_PLAN.md):
  a backbone is PROMISING if its mean validation AUC over seeds 0,1,2 (best of attn / cata) is >= 0.90 and
  ADOPTABLE if it is >= 0.932, i.e. at least 0.02 above the live CATA (0.912) with no seed below 0.912.
  Frozen MobileNetV2 (0.85) and the live CATA are baselines; nothing here touches the test set.

    python scripts/train_violence_backbones.py --features cache/backbones --variants attn cata
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_violence_kaggle import Head, best_thr, metrics, predict  # noqa: E402

LIVE_CATA_VAL_AUC = ("cache/kaggle_runs/cata-rwf/out/cata_rwf.json", "cata")
PROMISING, ADOPTABLE = 0.90, 0.932


def align(feature_paths: np.ndarray, feats: np.ndarray, paths: list[str]) -> np.ndarray:
    """Rows of `feats` reordered to follow `paths` (the order of train.npz); every path must be present."""
    index = {str(p): i for i, p in enumerate(feature_paths)}
    missing = [p for p in paths if p not in index]
    if missing:
        raise ValueError(f"{len(missing)} clips have no features, e.g. {missing[0]}")
    return feats[[index[p] for p in paths]]


def train_head(X: np.ndarray, M: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, variant: str, seed: int,
               epochs: int = 30, patience: int = 5, bs: int = 32, lr: float = 1e-3) -> dict:
    """Train one head on the train rows and keep the epoch with the best validation AUC.

    Returns the best state, the normalisation statistics (TRAIN rows only), the validation scores and the epoch.
    """
    mu, sd = X[tr].mean((0, 1), keepdims=True), X[tr].std((0, 1), keepdims=True) + 1e-6
    Xn = torch.from_numpy(((X - mu) / sd).astype(np.float32))
    mm, ms = float(M[tr].mean()), float(M[tr].std() + 1e-8)
    Mn = torch.from_numpy(((M - mm) / ms).astype(np.float32))
    yt = torch.from_numpy(y.astype(np.float32))
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Head(variant, d_in=X.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    pw = torch.tensor((y[tr] == 0).sum() / (y[tr] == 1).sum(), dtype=torch.float32)
    lossf, gen = nn.BCEWithLogitsLoss(pos_weight=pw), torch.Generator().manual_seed(seed)
    tr_idx = torch.from_numpy(np.flatnonzero(tr))
    best, bad, best_state, best_ep = -1.0, 0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=gen)]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = lossf(model(Xn[b], Mn[b])[0], yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        auc = roc_auc_score(y[va], predict(model, Xn[va], Mn[va]))
        if auc > best:
            best, bad, best_state, best_ep = auc, 0, copy.deepcopy(model.state_dict()), ep
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"state": best_state, "mu": mu, "sd": sd, "motion_mu": mm, "motion_sd": ms, "best_epoch": best_ep,
            "val_scores": predict(model, Xn[va], Mn[va]), "params": sum(p.numel() for p in model.parameters())}


def fit(X: np.ndarray, M: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, variant: str, seed: int,
        epochs: int = 30, patience: int = 5, bs: int = 32, lr: float = 1e-3) -> dict:
    """Train one head and report its validation metrics (threshold at max F1 on validation)."""
    r = train_head(X, M, y, tr, va, variant, seed, epochs, patience, bs, lr)
    return {"best_epoch": r["best_epoch"], "val": metrics(y[va], r["val_scores"], best_thr(y[va], r["val_scores"])),
            "params": r["params"]}


def verdict(mean_auc: float, seed_aucs: list[float], live: float) -> str:
    """Apply the pre-declared rule."""
    if mean_auc >= ADOPTABLE and min(seed_aucs) >= live:
        return "adoptable"
    return "promising" if mean_auc >= PROMISING else "rejected"


def baselines(base: Path) -> dict:
    """Validation AUCs of the existing models, read from their own result files."""
    out: dict = {}
    for v in ("attn", "cata"):
        files = sorted((base / "results").glob(f"e1_{v}_seed*.json"))
        out[f"frozen_mobilenetv2_{v}"] = float(np.mean([json.loads(f.read_text())["val"]["auc"] for f in files]))
    path, key = LIVE_CATA_VAL_AUC
    if Path(path).is_file():
        out["live_cata_finetuned"] = json.loads(Path(path).read_text())["results"][key]["val"]["auc"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="cache/uniguard_out")
    ap.add_argument("--features", default="cache/backbones", help="folder with feats_<name>.npz")
    ap.add_argument("--variants", nargs="+", default=["attn", "cata"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default=f"outputs/experiments/{time.strftime('%Y-%m-%d')}_e5_backbones")
    a = ap.parse_args()
    base, out = Path(a.base), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(base / "rwf_features" / "train.npz")  # official train only; test.npz is never opened
    paths = [str(p) for p in z["paths"]]
    split = pd.read_csv(base / "splits" / "rwf_split.csv").set_index("path")["split"]
    sp = np.array([split[p] for p in paths])
    tr, va = sp == "train", sp == "val"
    M, y = z["motion"].astype(np.float32), z["labels"].astype(np.float32)
    live = baselines(base).get("live_cata_finetuned", 0.9116)
    summary: dict = {"data_source": "RWF-2000 official train folder: our train / validation split (test never opened)",
                     "rule": {"promising": PROMISING, "adoptable": ADOPTABLE, "live_cata_val_auc": live},
                     "baselines": baselines(base), "n_train": int(tr.sum()), "n_val": int(va.sum()), "runs": {}}
    for f in sorted(Path(a.features).glob("feats_*.npz")):
        name = f.stem[len("feats_"):]
        zf = np.load(f)
        X = align(zf["paths"], zf["feats"], paths).astype(np.float32)
        for variant in a.variants:
            results = []
            for seed in a.seeds:
                r = fit(X, M, y, tr, va, variant, seed) | {"seed": seed}
                results.append(r)
                print(f"{name} {variant} seed{seed}: val AUC {r['val']['auc']:.4f} (epoch {r['best_epoch']})", flush=True)
            aucs = [r["val"]["auc"] for r in results]
            summary["runs"][f"{name}/{variant}"] = {"dim": int(X.shape[-1]), "seed_val_auc": aucs,
                                                    "mean_val_auc": float(np.mean(aucs)), "runs": results,
                                                    "verdict": verdict(float(np.mean(aucs)), aucs, live)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: (round(v["mean_val_auc"], 4), v["verdict"]) for k, v in summary["runs"].items()}, indent=2))


if __name__ == "__main__":
    main()

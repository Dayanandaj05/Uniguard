"""Alert thresholds for the CATA model, from its validation scores only (Kaggle job).

Potential = the max-F1 threshold; Critical = the lowest threshold with at most 1% false positives.
Attach the training notebook's output; the official RWF test folder is not read.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cata import decode, predict, rwf_items
from src.models.cata import load_cata


def thresholds(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, cut = precision_recall_curve(labels, scores)
    t1 = float(cut[np.argmax(2 * precision * recall / (precision + recall + 1e-9))])
    t2 = float(np.quantile(scores[labels == 0], 0.99))
    return t1, max(t1, float(np.nextafter(t2, 1.0)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    a = ap.parse_args()
    archive = next(p for p in Path("/kaggle/input").rglob("out.zip"))
    zipfile.ZipFile(archive).extract("cata.pt", "/kaggle/temp/w")
    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
    assert len(roots) == 1, roots
    clips, labels = decode(rwf_items(Path(a.split_csv), roots[0])["val"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scores = predict(load_cata("/kaggle/temp/w/cata.pt").to(device), clips, device)
    t1, t2 = thresholds(labels, scores)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cata_thresholds.json").write_text(json.dumps(
        {"data_source": "RWF-2000 train folder, our validation split", "n": len(labels),
         "val_auc": float(roc_auc_score(labels, scores)), "t1_potential": t1, "t2_critical": t2,
         "val_f1_at_t1": float(f1_score(labels, scores >= t1))}, indent=2))
    np.savez(out / "cata_val_scores.npz", labels=labels, scores=scores)


if __name__ == "__main__":
    main()

"""Train the Tier 2 ViolenceHead (mean, attn, or cata) on cached RWF-2000 features.

Usage:
    python scripts/train_violence.py --variant cata --seed 0

Reads ONLY from local cached features (`cache/rwf_features/train.npz`) and the
carved split manifest (`cache/splits/rwf_split.csv`, using `split == "train"`
and `split == "val"`). Never touches `data_root` or any held-out evaluation split.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

# Allow `python scripts/train_violence.py` without PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from src.common.paths import assert_not_inside_data_root, load_paths
from src.models.violence_head import VALID_VARIANTS, PoolVariant, ViolenceHead


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


def select_device() -> str:
    """Return 'mps' on Apple silicon when available, else 'cpu'."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _compute_best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the probability threshold on validation predictions maximizing F1."""
    unique_scores = np.unique(scores)
    candidates = np.unique(np.concatenate([unique_scores, np.array([0.5])]))

    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        preds = (scores >= thr).astype(np.int64)
        score_f1 = float(f1_score(y_true, preds, zero_division=0))
        if score_f1 > best_f1 or (
            np.isclose(score_f1, best_f1) and abs(float(thr) - 0.5) < abs(best_thr - 0.5)
        ):
            best_f1 = score_f1
            best_thr = float(thr)
    return best_thr


def _compute_best_bal_acc_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the probability threshold on validation predictions maximizing balanced accuracy."""
    unique_scores = np.unique(scores)
    candidates = np.unique(np.concatenate([unique_scores, np.array([0.5])]))

    best_thr = 0.5
    best_bacc = -1.0
    for thr in candidates:
        preds = (scores >= thr).astype(np.int64)
        bacc = float(balanced_accuracy_score(y_true, preds))
        if bacc > best_bacc or (
            np.isclose(bacc, best_bacc) and abs(float(thr) - 0.5) < abs(best_thr - 0.5)
        ):
            best_bacc = bacc
            best_thr = float(thr)
    return best_thr


def _safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC, returning 0.5 if only one class is present in `y_true`."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, scores))


def _evaluate_loader(
    model: ViolenceHead,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model loss and predicted probabilities over a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.no_grad():
        for feats_b, motion_b, labels_b in loader:
            feats_b = feats_b.to(device)
            motion_b = motion_b.to(device)
            labels_b = labels_b.to(device)

            logits, _ = model(feats_b, motion_b)
            loss = criterion(logits, labels_b)
            probs = torch.sigmoid(logits)

            batch_n = labels_b.shape[0]
            total_loss += float(loss.item()) * batch_n
            total_items += batch_n
            all_probs.append(probs.detach().cpu().numpy())
            all_labels.append(labels_b.detach().cpu().numpy())

    mean_loss = total_loss / max(total_items, 1)
    return mean_loss, np.concatenate(all_labels), np.concatenate(all_probs)


def load_rwf_train_val(
    features_npz: Path,
    split_csv: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
]:
    """Load train and validation arrays strictly from `train.npz` + `rwf_split.csv`.

    Only rows with `split == "train"` and `split == "val"` are selected so the
    official held-out evaluation folder is never accessed during training.
    """
    split_df = pd.read_csv(split_csv)
    if "path" not in split_df.columns or "split" not in split_df.columns:
        raise ValueError(
            f"Expected 'path' and 'split' columns in {split_csv}, "
            f"found {list(split_df.columns)}"
        )

    train_rows = split_df[split_df["split"] == "train"]
    val_rows = split_df[split_df["split"] == "val"]
    if train_rows.empty or val_rows.empty:
        raise ValueError(
            f"Split CSV {split_csv} must contain non-empty 'train' and 'val' rows."
        )

    with np.load(features_npz, allow_pickle=False) as npz:
        feats = npz["feats"].astype(np.float32)
        motion = npz["motion"].astype(np.float32)
        labels = npz["labels"].astype(np.float32)
        paths = [str(p) for p in npz["paths"]]

    path_to_idx = {p: i for i, p in enumerate(paths)}

    def _gather(rows: pd.DataFrame, split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        row_paths = [str(p) for p in rows["path"].tolist()]
        missing = [p for p in row_paths if p not in path_to_idx]
        if missing:
            raise KeyError(
                f"{len(missing)} '{split_name}' paths from {split_csv} were not found "
                f"in {features_npz} (e.g. {missing[0]})."
            )
        idx = np.array([path_to_idx[p] for p in row_paths], dtype=np.int64)
        return feats[idx], motion[idx], labels[idx], row_paths

    X_train, m_train, y_train, _ = _gather(train_rows, "train")
    X_val, m_val, y_val, val_paths = _gather(val_rows, "val")
    return X_train, m_train, y_train, X_val, m_val, y_val, val_paths


def train_model(
    X_train: np.ndarray,
    m_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    m_val: np.ndarray,
    y_val: np.ndarray,
    output_dir: Path | str,
    *,
    variant: PoolVariant = "cata",
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 5,
    checkpoint_dir: Path | str | None = None,
    val_paths: Sequence[str] | None = None,
    data_source: str = "rwf2000_real",
    device: str | None = None,
) -> dict[str, Any]:
    """Train a `ViolenceHead` model with early stopping on validation ROC-AUC.

    Saves per-epoch resume checkpoints, best model checkpoint, validation
    predictions CSV, and metrics JSON inside `output_dir` (and `checkpoint_dir`).
    """
    seed_everything(seed)
    resolved_device = device if device is not None else select_device()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else (out_dir / "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resolved_val_paths = (
        list(val_paths)
        if val_paths is not None
        else [f"val_sample_{i:04d}" for i in range(len(y_val))]
    )
    if len(resolved_val_paths) != len(y_val):
        raise ValueError(
            f"val_paths length ({len(resolved_val_paths)}) != y_val length ({len(y_val)})."
        )

    train_ds = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32),
        torch.as_tensor(m_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.as_tensor(X_val, dtype=torch.float32),
        torch.as_tensor(m_val, dtype=torch.float32),
        torch.as_tensor(y_val, dtype=torch.float32),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    feat_dim = int(X_train.shape[-1])
    model = ViolenceHead(variant=variant, feat_dim=feat_dim).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    # Weight positive class inversely to frequency so imbalanced splits still train cleanly.
    pos_count = float(np.sum(y_train == 1))
    neg_count = float(np.sum(y_train == 0))
    pos_weight_val = neg_count / max(pos_count, 1.0)
    pos_weight_tensor = torch.tensor(
        [pos_weight_val], dtype=torch.float32, device=resolved_device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    last_ckpt_path = ckpt_dir / f"violence_{variant}_seed{seed}_last.pt"
    best_ckpt_path = ckpt_dir / f"violence_{variant}_seed{seed}_best.pt"

    start_epoch = 1
    best_auc = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    stopped_early = False
    history: list[dict[str, float | int]] = []

    if last_ckpt_path.exists():
        # weights_only=False is required because checkpoint stores Python history dicts.
        ckpt = torch.load(last_ckpt_path, map_location=resolved_device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_auc = float(ckpt["best_auc"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        stopped_early = bool(ckpt.get("stopped_early", False))
        history = list(ckpt["history"])

    if not stopped_early:
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_count = 0

            for feats_b, motion_b, labels_b in train_loader:
                feats_b = feats_b.to(resolved_device)
                motion_b = motion_b.to(resolved_device)
                labels_b = labels_b.to(resolved_device)

                optimizer.zero_grad()
                logits, _ = model(feats_b, motion_b)
                loss = criterion(logits, labels_b)
                loss.backward()
                optimizer.step()

                batch_n = labels_b.shape[0]
                train_loss_sum += float(loss.item()) * batch_n
                train_count += batch_n

            train_loss = train_loss_sum / max(train_count, 1)
            val_loss, val_labels_arr, val_probs_arr = _evaluate_loader(
                model, val_loader, criterion, resolved_device
            )
            val_auc = _safe_roc_auc(val_labels_arr, val_probs_arr)

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "val_auc": round(val_auc, 6),
                }
            )

            if val_auc > best_auc + 1e-6:
                best_auc = val_auc
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_auc": best_auc,
                    },
                    best_ckpt_path,
                )
            else:
                epochs_no_improve += 1

            stopped_early = epochs_no_improve >= patience
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_auc": best_auc,
                    "best_epoch": best_epoch,
                    "epochs_no_improve": epochs_no_improve,
                    "stopped_early": stopped_early,
                    "history": history,
                },
                last_ckpt_path,
            )

            if stopped_early:
                break

    if best_ckpt_path.exists():
        best_state = torch.load(best_ckpt_path, map_location=resolved_device, weights_only=True)
        model.load_state_dict(best_state["model_state_dict"])

    _, final_val_labels, final_val_probs = _evaluate_loader(
        model, val_loader, criterion, resolved_device
    )
    y_val_int = final_val_labels.astype(np.int64)
    best_threshold = _compute_best_f1_threshold(y_val_int, final_val_probs)
    best_bal_threshold = _compute_best_bal_acc_threshold(y_val_int, final_val_probs)
    val_preds = (final_val_probs >= best_threshold).astype(np.int64)
    val_preds_bal = (final_val_probs >= best_bal_threshold).astype(np.int64)
    val_auc = _safe_roc_auc(y_val_int, final_val_probs)

    val_metrics = {
        "accuracy": float(accuracy_score(y_val_int, val_preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val_int, val_preds)),
        "precision": float(precision_score(y_val_int, val_preds, zero_division=0)),
        "recall": float(recall_score(y_val_int, val_preds, zero_division=0)),
        "f1": float(f1_score(y_val_int, val_preds, zero_division=0)),
        "auc": val_auc,
    }
    val_metrics_bal = {
        "accuracy": float(accuracy_score(y_val_int, val_preds_bal)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val_int, val_preds_bal)),
        "precision": float(precision_score(y_val_int, val_preds_bal, zero_division=0)),
        "recall": float(recall_score(y_val_int, val_preds_bal, zero_division=0)),
        "f1": float(f1_score(y_val_int, val_preds_bal, zero_division=0)),
        "auc": val_auc,
    }

    summary: dict[str, Any] = {
        "data_source": data_source,
        "variant": variant,
        "seed": seed,
        "device": resolved_device,
        "param_count": model.param_count(),
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "threshold_max_bal_acc": best_bal_threshold,
        "val_metrics": val_metrics,
        "val_metrics_max_bal_acc": val_metrics_bal,
        "history": history,
    }

    json_path = out_dir / f"e1_{variant}_seed{seed}.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    preds_path = out_dir / f"preds_val_{variant}_seed{seed}.csv"
    with preds_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "score"])
        for p, lbl, prob in zip(resolved_val_paths, y_val_int, final_val_probs):
            writer.writerow([p, int(lbl), f"{float(prob):.6f}"])

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `train_violence.py`."""
    parser = argparse.ArgumentParser(
        description="Train ViolenceHead on cached RWF-2000 training/validation features."
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="cata",
        choices=list(VALID_VARIANTS),
        help="Temporal pooling variant.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate.")
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to YAML config (defaults to configs/default.yaml).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for training `ViolenceHead`."""
    args = build_arg_parser().parse_args(argv)
    paths = load_paths(args.config)
    paths.ensure_writable_dirs()

    features_npz = assert_not_inside_data_root(
        paths.cache_dir / "rwf_features" / "train.npz",
        paths.data_root,
        label="features_npz",
    )
    split_csv = assert_not_inside_data_root(
        paths.cache_dir / "splits" / "rwf_split.csv",
        paths.data_root,
        label="split_csv",
    )

    if not features_npz.exists() or not split_csv.exists():
        missing_items = [str(p) for p in (features_npz, split_csv) if not p.exists()]
        print(
            "Missing preprocessed cache files:\n"
            + "\n".join(f"  - {item}" for item in missing_items)
            + "\nPlease run preprocessing first (scripts/preprocess_rwf.py) before training."
        )
        return 0

    X_train, m_train, y_train, X_val, m_val, y_val, val_paths = load_rwf_train_val(
        features_npz, split_csv
    )

    ckpt_dir = assert_not_inside_data_root(
        paths.cache_dir / "checkpoints", paths.data_root, label="checkpoint_dir"
    )
    summary = train_model(
        X_train,
        m_train,
        y_train,
        X_val,
        m_val,
        y_val,
        output_dir=paths.results_dir,
        variant=args.variant,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        checkpoint_dir=ckpt_dir,
        val_paths=val_paths,
        data_source="rwf2000_real",
    )
    print(
        f"Training finished | variant={summary['variant']} seed={summary['seed']} "
        f"best_epoch={summary['best_epoch']} val_auc={summary['val_metrics']['auc']:.4f} "
        f"val_f1={summary['val_metrics']['f1']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


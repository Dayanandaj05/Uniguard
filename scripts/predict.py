"""Run inference with a trained ViolenceHead best checkpoint on val or test splits.

Examples:
    python scripts/predict.py --variant cata --seed 0 --split val
    python scripts/predict.py --variant cata --seed 0 --split test --hyperparameters_frozen

Guards:
- Enforces strict path alignment between `rwf_split.csv` and feature `.npz` files.
- Refuses `--split test` unless BOTH `outputs/results/e1_{variant}_seed{seed}.json`
  exists and `--hyperparameters_frozen` is passed, and logs every test run to
  `outputs/results/test_access_log.csv`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

# Allow `python scripts/predict.py` without PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch

from src.common.paths import assert_not_inside_data_root, load_paths
from src.models.violence_head import VALID_VARIANTS, PoolVariant, ViolenceHead


def select_device() -> str:
    """Return 'mps' on Apple silicon when available, else 'cpu'."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_val_features_aligned(
    features_npz: Path,
    split_csv: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load `split == 'val'` clips from `train.npz` and assert strict path alignment."""
    if not features_npz.is_file():
        raise FileNotFoundError(
            f"Missing cached training/validation features: {features_npz}. "
            "Run preprocessing first."
        )
    if not split_csv.is_file():
        raise FileNotFoundError(
            f"Missing split CSV: {split_csv}. Run preprocessing first."
        )

    split_df = pd.read_csv(split_csv)
    if "path" not in split_df.columns or "split" not in split_df.columns:
        raise ValueError(
            f"Split CSV '{split_csv}' must contain 'path' and 'split' columns; "
            f"found {list(split_df.columns)}."
        )

    val_rows = split_df[split_df["split"] == "val"]
    if val_rows.empty:
        raise ValueError(f"Split CSV '{split_csv}' contains no rows with split == 'val'.")

    val_paths = [str(p) for p in val_rows["path"].tolist()]
    if len(val_paths) != len(set(val_paths)):
        raise ValueError(f"Duplicate validation paths found in '{split_csv}'.")

    with np.load(features_npz, allow_pickle=False) as npz:
        for req_key in ("feats", "motion", "labels", "paths"):
            if req_key not in npz:
                raise KeyError(f"Missing key '{req_key}' in '{features_npz}'.")
        feats = npz["feats"].astype(np.float32)
        motion = npz["motion"].astype(np.float32)
        labels = npz["labels"].astype(np.int64)
        npz_paths = [str(p) for p in npz["paths"].tolist()]

    if not (feats.shape[0] == motion.shape[0] == labels.shape[0] == len(npz_paths)):
        raise ValueError(
            f"Length mismatch inside '{features_npz}': "
            f"feats={feats.shape[0]}, motion={motion.shape[0]}, "
            f"labels={labels.shape[0]}, paths={len(npz_paths)}."
        )
    if len(npz_paths) != len(set(npz_paths)):
        raise ValueError(f"Duplicate paths found inside '{features_npz}'.")

    path_to_idx = {p: idx for idx, p in enumerate(npz_paths)}
    missing = [p for p in val_paths if p not in path_to_idx]
    if missing:
        raise ValueError(
            f"Path alignment failure: {len(missing)} val path(s) in '{split_csv}' "
            f"are missing from '{features_npz}' (first missing: '{missing[0]}')."
        )

    indices = np.array([path_to_idx[p] for p in val_paths], dtype=np.int64)
    aligned_feats = feats[indices]
    aligned_motion = motion[indices]
    aligned_labels = labels[indices]
    aligned_paths = [npz_paths[i] for i in indices]

    assert aligned_paths == val_paths, "Internal path alignment mismatch."

    if "label" in val_rows.columns:
        csv_labels = val_rows["label"].to_numpy(dtype=np.int64)
        if not np.array_equal(csv_labels, aligned_labels):
            raise ValueError(
                f"Label alignment mismatch between '{split_csv}' and '{features_npz}'."
            )

    return aligned_feats, aligned_motion, aligned_labels, aligned_paths


def load_test_features_aligned(
    test_npz: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load `test.npz` and assert internal shape/path alignment."""
    if not test_npz.is_file():
        raise FileNotFoundError(
            f"Missing cached test features: {test_npz}. Run preprocessing first."
        )

    with np.load(test_npz, allow_pickle=False) as npz:
        for req_key in ("feats", "motion", "labels", "paths"):
            if req_key not in npz:
                raise KeyError(f"Missing key '{req_key}' in '{test_npz}'.")
        feats = npz["feats"].astype(np.float32)
        motion = npz["motion"].astype(np.float32)
        labels = npz["labels"].astype(np.int64)
        paths = [str(p) for p in npz["paths"].tolist()]

    n = len(paths)
    if n == 0:
        raise ValueError(f"Test feature archive '{test_npz}' is empty.")
    if not (feats.shape[0] == motion.shape[0] == labels.shape[0] == n):
        raise ValueError(
            f"Alignment failure inside '{test_npz}': "
            f"feats={feats.shape[0]}, motion={motion.shape[0]}, "
            f"labels={labels.shape[0]}, paths={n}."
        )
    if any(not p.strip() for p in paths):
        raise ValueError(f"Empty path string detected in '{test_npz}'.")
    if len(paths) != len(set(paths)):
        raise ValueError(f"Duplicate paths detected in '{test_npz}'.")

    return feats, motion, labels, paths


def _append_test_access_log(log_path: Path, variant: str, seed: int) -> None:
    """Append an auditable UTC timestamp record for a test-split prediction run."""
    write_header = not log_path.exists()
    timestamp = datetime.now(timezone.utc).isoformat()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["timestamp", "variant", "seed"])
        writer.writerow([timestamp, variant, int(seed)])


def run_predict(
    *,
    variant: PoolVariant,
    seed: int,
    split: str,
    cache_dir: Path | str,
    results_dir: Path | str,
    hyperparameters_frozen: bool = False,
    batch_size: int = 32,
    device: str | None = None,
) -> dict[str, Any]:
    """Load the best checkpoint for `(variant, seed)` and write prediction outputs."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Expected {VALID_VARIANTS}.")
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported split '{split}'. Expected 'val' or 'test'.")

    cache_path = Path(cache_dir)
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Enforce strict test-access guard before loading any test features.
    if split == "test":
        val_json_path = out_dir / f"e1_{variant}_seed{seed}.json"
        if not hyperparameters_frozen:
            raise PermissionError(
                "Refusing '--split test' without '--hyperparameters_frozen'. "
                "Confirm all hyperparameters and validation thresholds are frozen first."
            )
        if not val_json_path.is_file():
            raise FileNotFoundError(
                f"Refusing '--split test': required validation result file "
                f"'{val_json_path}' does not exist."
            )
        with val_json_path.open("r", encoding="utf-8") as handle:
            val_payload = json.load(handle)
        if "threshold" not in val_payload:
            raise KeyError(
                f"Validation JSON '{val_json_path}' must contain a 'threshold' field."
            )

    best_ckpt_path = cache_path / "checkpoints" / f"violence_{variant}_seed{seed}_best.pt"
    if not best_ckpt_path.is_file():
        raise FileNotFoundError(
            f"Best checkpoint not found: {best_ckpt_path}. "
            f"Train the model first with `scripts/train_violence.py --variant {variant} --seed {seed}`."
        )

    if split == "val":
        feats, motion, labels, paths = load_val_features_aligned(
            cache_path / "rwf_features" / "train.npz",
            cache_path / "splits" / "rwf_split.csv",
        )
    else:
        feats, motion, labels, paths = load_test_features_aligned(
            cache_path / "rwf_features" / "test.npz"
        )

    resolved_device = device if device is not None else select_device()
    feat_dim = int(feats.shape[-1])
    model = ViolenceHead(variant=variant, feat_dim=feat_dim).to(resolved_device)

    ckpt = torch.load(best_ckpt_path, map_location=resolved_device, weights_only=True)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    scores_list: list[np.ndarray] = []
    attn_list: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            end = start + batch_size
            fb = torch.as_tensor(feats[start:end], dtype=torch.float32, device=resolved_device)
            mb = torch.as_tensor(motion[start:end], dtype=torch.float32, device=resolved_device)
            logits, attn = model(fb, mb)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            scores_list.append(probs)
            if attn is not None:
                attn_list.append(attn.detach().cpu().numpy())

    all_scores = np.concatenate(scores_list)

    preds_csv_path = out_dir / f"preds_{split}_{variant}_seed{seed}.csv"
    with preds_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label", "score"])
        for p, lbl, sc in zip(paths, labels, all_scores):
            writer.writerow([p, int(lbl), f"{float(sc):.6f}"])

    attn_npz_path: Path | None = None
    if variant in ("attn", "cata"):
        all_attn = np.concatenate(attn_list, axis=0).astype(np.float32)
        attn_npz_path = out_dir / f"attn_{split}_{variant}_seed{seed}.npz"
        np.savez(
            attn_npz_path,
            attention=all_attn,
            motion=motion.astype(np.float32),
            paths=np.array(paths),
        )

    if split == "test":
        _append_test_access_log(out_dir / "test_access_log.csv", variant=variant, seed=seed)

    return {
        "split": split,
        "variant": variant,
        "seed": seed,
        "num_rows": len(paths),
        "preds_csv": str(preds_csv_path),
        "attn_npz": str(attn_npz_path) if attn_npz_path is not None else None,
        "checkpoint": str(best_ckpt_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `scripts/predict.py`."""
    parser = argparse.ArgumentParser(
        description="Run ViolenceHead best-checkpoint inference on val or test splits."
    )
    parser.add_argument(
        "--variant",
        type=str,
        required=True,
        choices=list(VALID_VARIANTS),
        help="Model pooling variant.",
    )
    parser.add_argument("--seed", type=int, required=True, help="Training seed.")
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["val", "test"],
        help="Split to run predictions on.",
    )
    parser.add_argument(
        "--hyperparameters_frozen",
        action="store_true",
        help="Required confirmation flag before running on --split test.",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Inference batch size.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `scripts/predict.py`."""
    args = build_arg_parser().parse_args(argv)
    paths = load_paths(args.config)
    paths.ensure_writable_dirs()

    cache_dir = assert_not_inside_data_root(
        paths.cache_dir, paths.data_root, label="cache_dir"
    )
    results_dir = assert_not_inside_data_root(
        paths.results_dir, paths.data_root, label="results_dir"
    )

    try:
        res = run_predict(
            variant=args.variant,
            seed=args.seed,
            split=args.split,
            cache_dir=cache_dir,
            results_dir=results_dir,
            hyperparameters_frozen=args.hyperparameters_frozen,
            batch_size=args.batch_size,
        )
    except (FileNotFoundError, PermissionError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Saved {res['num_rows']} predictions to {res['preds_csv']}"
        + (f" and attention to {res['attn_npz']}" if res["attn_npz"] else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


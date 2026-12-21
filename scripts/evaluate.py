"""Evaluate model prediction CSVs (`path,label,score`) on val or test splits.

Examples:
    # Select max-F1 threshold on validation predictions:
    python scripts/evaluate.py --split val --preds outputs/results/preds_val_cata_seed0.csv

    # Evaluate on test using the fixed validation threshold:
    python scripts/evaluate.py --split test \
        --preds preds_test_cata_seed0.csv preds_test_videomae.csv \
        --val_json outputs/results/e1_cata_seed0.json outputs/results/e1_videomae_val.json

Protocol rule (CONTEXT.md section 10 & 12):
Test evaluation NEVER selects or tunes a threshold on test predictions; it
requires `--val_json` containing a pre-selected validation `"threshold"`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

# Allow `python scripts/evaluate.py` without PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.common.paths import assert_not_inside_data_root, load_paths
from src.eval.analysis import build_failure_table
from src.eval.metrics import (
    aggregate_seed_metrics,
    bootstrap_ci,
    choose_threshold_max_f1,
    compute_classification_metrics,
    mcnemar_exact_test,
)


def _infer_model_name(preds_path: Path) -> str:
    """Derive a clean model run name from a prediction CSV filename."""
    stem = preds_path.stem
    stem = re.sub(r"^preds_(val|test)_", "", stem)
    stem = re.sub(r"^preds_", "", stem)
    return stem


def _strip_seed_suffix(name: str) -> str:
    """Group multiple seeds of the same model variant (e.g. `cata_seed0` -> `cata`)."""
    return re.sub(r"_seed\d+$", "", name)


def _load_preds_csv(csv_path: Path) -> pd.DataFrame:
    """Load and validate a `(path, label, score)` predictions CSV."""
    df = pd.read_csv(csv_path)
    required = {"path", "label", "score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Prediction CSV '{csv_path}' is missing required columns {sorted(missing)}. "
            f"Found {list(df.columns)}."
        )
    if df.empty:
        raise ValueError(f"Prediction CSV '{csv_path}' contains no rows.")
    return df


def _load_threshold_from_val_json(json_path: Path) -> float:
    """Extract the validation threshold from a result JSON file."""
    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "threshold" not in payload:
        raise KeyError(
            f"Validation JSON '{json_path}' does not contain a 'threshold' field."
        )
    return float(payload["threshold"])


def _load_motion_lookup(motion_npz: Path | None) -> dict[str, float]:
    """Optionally load mean per-clip motion energy keyed by clip path."""
    if motion_npz is None:
        return {}
    with np.load(motion_npz, allow_pickle=False) as npz:
        paths = [str(p) for p in npz["paths"]]
        motion = npz["motion"].astype(np.float64)
    return {p: float(np.mean(m)) for p, m in zip(paths, motion)}


def evaluate_predictions(
    *,
    split: str,
    preds_paths: Sequence[Path | str],
    output_dir: Path | str,
    val_jsons: Sequence[Path | str] | None = None,
    names: Sequence[str] | None = None,
    data_source: str | None = None,
    motion_npz: Path | str | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate one or more prediction CSVs and write metrics, tables, and failure CSV."""
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported split '{split}'. Expected 'val' or 'test'.")
    if not preds_paths:
        raise ValueError("At least one --preds CSV path must be provided.")

    preds_files = [Path(p) for p in preds_paths]
    for p in preds_files:
        if not p.is_file():
            raise FileNotFoundError(f"Prediction CSV not found: {p}")

    val_json_files = [Path(v) for v in (val_jsons or [])]
    for vj in val_json_files:
        if not vj.is_file():
            raise FileNotFoundError(f"Validation result JSON not found: {vj}")

    # Enforce strict no-threshold-tuning rule on the held-out test split.
    if split == "test" and not val_json_files:
        raise ValueError(
            "Refusing to evaluate '--split test' without '--val_json'. "
            "Test evaluation must reuse a fixed threshold selected on validation."
        )

    if val_json_files and len(val_json_files) not in (1, len(preds_files)):
        raise ValueError(
            f"Number of --val_json files ({len(val_json_files)}) must be 1 or match "
            f"number of --preds files ({len(preds_files)})."
        )

    if names is not None and len(names) != len(preds_files):
        raise ValueError(
            f"Number of --names ({len(names)}) must match --preds ({len(preds_files)})."
        )

    resolved_names = (
        list(names) if names is not None else [_infer_model_name(p) for p in preds_files]
    )
    resolved_source = data_source or f"rwf2000_{split}"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    motion_lookup = _load_motion_lookup(Path(motion_npz) if motion_npz else None)

    run_records: list[dict[str, Any]] = []
    failure_frames: list[pd.DataFrame] = []

    for idx, (pred_file, model_name) in enumerate(zip(preds_files, resolved_names)):
        df = _load_preds_csv(pred_file)
        labels = df["label"].to_numpy(dtype=np.int64)
        scores = df["score"].to_numpy(dtype=np.float64)
        paths_list = [str(p) for p in df["path"].tolist()]

        if val_json_files:
            vj_path = val_json_files[0] if len(val_json_files) == 1 else val_json_files[idx]
            threshold = _load_threshold_from_val_json(vj_path)
            threshold_source = str(vj_path)
        else:
            # Only reachable for split == "val".
            threshold = choose_threshold_max_f1(labels, scores)
            threshold_source = "val_max_f1"

        metrics = compute_classification_metrics(labels, scores, threshold=threshold)
        ci = bootstrap_ci(
            labels, scores, threshold=threshold, n_resamples=n_resamples, seed=seed
        )

        record = {
            "data_source": resolved_source,
            "split": split,
            "model_name": model_name,
            "model_group": _strip_seed_suffix(model_name),
            "preds_file": str(pred_file),
            "threshold": threshold,
            "threshold_source": threshold_source,
            "metrics": metrics,
            "bootstrap_ci": ci,
        }
        metrics_json_path = out_dir / f"metrics_{model_name}.json"
        with metrics_json_path.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)

        mean_motion = (
            np.array([motion_lookup.get(p, np.nan) for p in paths_list], dtype=np.float64)
            if motion_lookup
            else None
        )
        fail_df = build_failure_table(
            paths_list, labels, scores, threshold=threshold, mean_motion=mean_motion, top_k=10
        )
        fail_df.insert(0, "model", model_name)
        failure_frames.append(fail_df)

        run_records.append(
            {
                **record,
                "df": df.assign(pred=(scores >= threshold).astype(np.int64)),
            }
        )

    # Pairwise exact McNemar tests across models that share clip paths.
    mcnemar_rows: list[dict[str, Any]] = []
    mcnemar_by_run: dict[str, list[str]] = {r["model_name"]: [] for r in run_records}
    for rec_a, rec_b in itertools.combinations(run_records, 2):
        merged = pd.merge(
            rec_a["df"][["path", "label", "pred"]],
            rec_b["df"][["path", "label", "pred"]],
            on="path",
            suffixes=("_a", "_b"),
        )
        if merged.empty or not np.array_equal(
            merged["label_a"].to_numpy(), merged["label_b"].to_numpy()
        ):
            continue
        res = mcnemar_exact_test(
            merged["label_a"].to_numpy(),
            merged["pred_a"].to_numpy(),
            merged["pred_b"].to_numpy(),
        )
        mcnemar_rows.append(
            {
                "model_a": rec_a["model_name"],
                "model_b": rec_b["model_name"],
                "n_common": int(len(merged)),
                "b": res["b"],
                "c": res["c"],
                "p_value": res["p_value"],
            }
        )
        mcnemar_by_run[rec_a["model_name"]].append(
            f"vs {rec_b['model_name']}: p={res['p_value']:.4f}"
        )
        mcnemar_by_run[rec_b["model_name"]].append(
            f"vs {rec_a['model_name']}: p={res['p_value']:.4f}"
        )

    # Aggregate across seeds per model_group for e1_table.{csv,md}.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in run_records:
        grouped.setdefault(r["model_group"], []).append(r)

    table_rows: list[dict[str, Any]] = []
    for group_name, group_runs in grouped.items():
        agg = aggregate_seed_metrics([r["metrics"] for r in group_runs])

        # Compute bootstrap CI on clip-averaged scores across seeds when aligned, else first run.
        first_ci = group_runs[0]["bootstrap_ci"]
        if len(group_runs) > 1:
            merged_scores = group_runs[0]["df"][["path", "label", "score"]].rename(
                columns={"score": "score_0"}
            )
            score_cols = ["score_0"]
            for i, gr in enumerate(group_runs[1:], start=1):
                col = f"score_{i}"
                score_cols.append(col)
                merged_scores = pd.merge(
                    merged_scores,
                    gr["df"][["path", "score"]].rename(columns={"score": col}),
                    on="path",
                )
            if not merged_scores.empty:
                avg_scores = merged_scores[score_cols].mean(axis=1).to_numpy()
                avg_labels = merged_scores["label"].to_numpy()
                mean_thr = float(np.mean([gr["threshold"] for gr in group_runs]))
                group_ci = bootstrap_ci(
                    avg_labels, avg_scores, threshold=mean_thr, n_resamples=n_resamples, seed=seed
                )
            else:
                group_ci = first_ci
        else:
            group_ci = first_ci

        mcnemar_notes = "; ".join(
            note for gr in group_runs for note in mcnemar_by_run.get(gr["model_name"], [])
        )
        table_rows.append(
            {
                "model": group_name,
                "num_seeds": len(group_runs),
                "acc_mean": agg["accuracy"]["mean"],
                "acc_std": agg["accuracy"]["std"],
                "acc_ci_95": f"[{group_ci['accuracy']['low']:.4f}, {group_ci['accuracy']['high']:.4f}]",
                "precision_mean": agg["precision"]["mean"],
                "precision_std": agg["precision"]["std"],
                "recall_mean": agg["recall"]["mean"],
                "recall_std": agg["recall"]["std"],
                "f1_mean": agg["f1"]["mean"],
                "f1_std": agg["f1"]["std"],
                "auc_mean": agg["auc"]["mean"],
                "auc_std": agg["auc"]["std"],
                "auc_ci_95": f"[{group_ci['auc']['low']:.4f}, {group_ci['auc']['high']:.4f}]",
                "mcnemar_pvalues": mcnemar_notes or "N/A",
            }
        )

    table_df = pd.DataFrame(table_rows)
    table_csv_path = out_dir / "e1_table.csv"
    table_df.to_csv(table_csv_path, index=False)

    md_lines = [
        f"# Evaluation Summary (`split={split}`, `data_source={resolved_source}`)",
        "",
        "| Model | Seeds | Accuracy | Acc 95% CI | Precision | Recall | F1 | AUC | AUC 95% CI |",
        "|---|---:|---|---|---|---|---|---|---|",
    ]
    for row in table_rows:
        md_lines.append(
            f"| {row['model']} | {row['num_seeds']} | "
            f"{row['acc_mean']:.4f} ± {row['acc_std']:.4f} | {row['acc_ci_95']} | "
            f"{row['precision_mean']:.4f} ± {row['precision_std']:.4f} | "
            f"{row['recall_mean']:.4f} ± {row['recall_std']:.4f} | "
            f"{row['f1_mean']:.4f} ± {row['f1_std']:.4f} | "
            f"{row['auc_mean']:.4f} ± {row['auc_std']:.4f} | {row['auc_ci_95']} |"
        )

    if mcnemar_rows:
        md_lines.extend(
            [
                "",
                "## Pairwise Exact McNemar Tests",
                "",
                "| Model A | Model B | N | b (A✓ B✗) | c (A✗ B✓) | p-value |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for mr in mcnemar_rows:
            md_lines.append(
                f"| {mr['model_a']} | {mr['model_b']} | {mr['n_common']} | "
                f"{mr['b']} | {mr['c']} | {mr['p_value']:.6f} |"
            )

    table_md_path = out_dir / "e1_table.md"
    table_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    failure_df = (
        pd.concat(failure_frames, ignore_index=True)
        if failure_frames
        else pd.DataFrame(
            columns=["model", "failure_type", "path", "label", "score", "threshold", "mean_motion"]
        )
    )
    failure_csv_path = out_dir / "failure_cases.csv"
    failure_df.to_csv(failure_csv_path, index=False)

    return {
        "data_source": resolved_source,
        "split": split,
        "runs": [
            {k: v for k, v in r.items() if k != "df"} for r in run_records
        ],
        "mcnemar": mcnemar_rows,
        "table_csv": str(table_csv_path),
        "table_md": str(table_md_path),
        "failure_csv": str(failure_csv_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `scripts/evaluate.py`."""
    parser = argparse.ArgumentParser(
        description="Evaluate prediction CSVs (path,label,score) and build summary tables."
    )
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["val", "test"],
        help="Dataset split being evaluated.",
    )
    parser.add_argument(
        "--preds",
        type=str,
        nargs="+",
        required=True,
        help="One or more prediction CSVs with columns: path,label,score.",
    )
    parser.add_argument(
        "--val_json",
        type=str,
        nargs="*",
        default=None,
        help="Validation JSON file(s) containing 'threshold'. Required when --split test.",
    )
    parser.add_argument(
        "--names",
        type=str,
        nargs="*",
        default=None,
        help="Optional display names matching --preds.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (defaults to outputs/results/).",
    )
    parser.add_argument(
        "--data_source",
        type=str,
        default=None,
        help="Dataset provenance tag stored in every output JSON.",
    )
    parser.add_argument(
        "--motion_npz",
        type=str,
        default=None,
        help="Optional NPZ file containing 'paths' and 'motion' for failure analysis.",
    )
    parser.add_argument("--n_resamples", type=int, default=1000, help="Bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `scripts/evaluate.py`."""
    args = build_arg_parser().parse_args(argv)
    paths = load_paths(args.config)
    paths.ensure_writable_dirs()

    out_dir = (
        assert_not_inside_data_root(
            Path(args.output_dir), paths.data_root, label="output_dir"
        )
        if args.output_dir is not None
        else paths.results_dir
    )

    try:
        summary = evaluate_predictions(
            split=args.split,
            preds_paths=args.preds,
            output_dir=out_dir,
            val_jsons=args.val_json,
            names=args.names,
            data_source=args.data_source,
            motion_npz=args.motion_npz,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Evaluated {len(summary['runs'])} prediction file(s) on split='{summary['split']}'. "
        f"Saved table to {summary['table_md']} and failures to {summary['failure_csv']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


"""Tests for `src.eval` (metrics, cost, analysis) and `scripts.evaluate`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

from scripts.evaluate import evaluate_predictions, main as evaluate_cli_main
from src.eval.analysis import (
    build_failure_table,
    compute_attention_motion_correlation,
    temporal_deletion_test,
)
from src.eval.cost import count_parameters, measure_inference_cost
from src.eval.metrics import (
    aggregate_seed_metrics,
    bootstrap_ci,
    choose_threshold_max_balanced_accuracy,
    choose_threshold_max_f1,
    compute_classification_metrics,
    mcnemar_exact_test,
)
from src.models.violence_head import ViolenceHead


def test_classification_metrics_match_sklearn() -> None:
    """Computed metrics and confusion matrix match scikit-learn exactly."""
    rng = np.random.default_rng(123)
    labels = rng.integers(0, 2, size=80)
    scores = np.clip(labels * 0.4 + rng.uniform(0.0, 0.6, size=80), 0.0, 1.0)
    thr = 0.55

    res = compute_classification_metrics(labels, scores, threshold=thr)
    preds = (scores >= thr).astype(int)

    assert res["accuracy"] == pytest.approx(accuracy_score(labels, preds))
    assert res["precision"] == pytest.approx(precision_score(labels, preds, zero_division=0))
    assert res["recall"] == pytest.approx(recall_score(labels, preds, zero_division=0))
    assert res["f1"] == pytest.approx(f1_score(labels, preds, zero_division=0))
    assert res["auc"] == pytest.approx(roc_auc_score(labels, scores))
    assert res["confusion_matrix"] == confusion_matrix(labels, preds, labels=[0, 1]).tolist()


def test_choose_threshold_max_f1_finds_separating_threshold() -> None:
    """Validation threshold chooser separates clean positive/negative score bands."""
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.25, 0.3, 0.7, 0.8, 0.85, 0.9])
    thr = choose_threshold_max_f1(labels, scores)
    metrics = compute_classification_metrics(labels, scores, threshold=thr)
    assert metrics["f1"] == pytest.approx(1.0)


def test_bootstrap_ci_contains_point_estimate() -> None:
    """95% bootstrap CIs contain the observed point estimates for accuracy and AUC."""
    rng = np.random.default_rng(9)
    labels = np.array([0] * 40 + [1] * 40)
    scores = np.concatenate(
        [rng.uniform(0.05, 0.65, size=40), rng.uniform(0.35, 0.95, size=40)]
    )
    ci = bootstrap_ci(labels, scores, threshold=0.5, n_resamples=1000, seed=42)

    for metric_name in ("accuracy", "auc"):
        entry = ci[metric_name]
        assert entry["low"] <= entry["point"] <= entry["high"]
        assert 0.0 <= entry["low"] < entry["high"] <= 1.0


def test_mcnemar_exact_test_identical_and_discordant() -> None:
    """McNemar returns p=1.0 for identical predictions and low p for lopsided pairs."""
    labels = np.array([0, 1] * 25)
    preds_a = labels.copy()
    preds_same = labels.copy()

    same_res = mcnemar_exact_test(labels, preds_a, preds_same)
    assert same_res["b"] == 0
    assert same_res["c"] == 0
    assert same_res["p_value"] == pytest.approx(1.0)

    # Model B flips 15 predictions wrong while Model A is always right.
    preds_worse = labels.copy()
    preds_worse[:15] = 1 - preds_worse[:15]
    diff_res = mcnemar_exact_test(labels, preds_a, preds_worse)
    assert diff_res["b"] == 15
    assert diff_res["c"] == 0
    assert diff_res["p_value"] < 1e-3


def test_aggregate_seed_metrics() -> None:
    """Mean and sample std across seeds match NumPy calculations."""
    runs = [
        {"accuracy": 0.80, "precision": 0.78, "recall": 0.82, "f1": 0.80, "auc": 0.85},
        {"accuracy": 0.84, "precision": 0.82, "recall": 0.86, "f1": 0.84, "auc": 0.89},
    ]
    agg = aggregate_seed_metrics(runs)
    assert agg["accuracy"]["mean"] == pytest.approx(0.82)
    assert agg["accuracy"]["std"] == pytest.approx(np.std([0.80, 0.84], ddof=1))


def test_cost_and_analysis_helpers() -> None:
    """Inference cost, failure table, attention-motion corr, and temporal deletion work."""
    torch.manual_seed(0)
    model = ViolenceHead(variant="cata")
    assert count_parameters(model) == model.param_count()

    feats = torch.randn(4, 16, 1280)
    motion = torch.rand(4, 16)
    cost = measure_inference_cost(
        model, feats, motion, device="cpu", warmup_runs=1, measure_runs=2, batch_size=2
    )
    assert cost["ms_per_clip"] > 0
    assert cost["fps"] > 0
    assert cost["param_count"] == model.param_count()

    # Attention-motion Pearson correlation
    attn = np.array([[0.1, 0.2, 0.7], [0.05, 0.9, 0.05]])
    mot = np.array([[0.1, 0.3, 0.8], [0.1, 0.95, 0.2]])
    corr = compute_attention_motion_correlation(attn, mot)
    assert corr["num_valid_clips"] == 2
    assert corr["mean_pearson_r"] > 0.9

    # Temporal deletion test
    del_res = temporal_deletion_test(
        model, feats, motion, device="cpu", top_k=3, num_random_draws=3, seed=42
    )
    assert del_res["top_k"] == 3
    assert del_res["num_random_draws"] == 3
    assert "mean_drop_top_k" in del_res and "mean_drop_random" in del_res

    # Failure table top-10 FP / FN
    paths = [f"clip_{i}.avi" for i in range(6)]
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.9, 0.7, 0.2, 0.1, 0.3, 0.8])
    fail_df = build_failure_table(paths, labels, scores, threshold=0.5, top_k=10)
    assert list(fail_df["failure_type"]) == ["FP", "FP", "FN", "FN"]
    assert list(fail_df["path"]) == ["clip_0.avi", "clip_1.avi", "clip_3.avi", "clip_4.avi"]


def test_evaluate_refuses_test_without_val_threshold(tmp_path: Path) -> None:
    """Test evaluation must fail if no validation threshold JSON is supplied."""
    preds_csv = tmp_path / "preds_test_cata_seed0.csv"
    pd.DataFrame(
        {
            "path": ["val/Fight/a.avi", "val/NonFight/b.avi"],
            "label": [1, 0],
            "score": [0.9, 0.1],
        }
    ).to_csv(preds_csv, index=False)

    with pytest.raises(ValueError, match="--val_json"):
        evaluate_predictions(
            split="test",
            preds_paths=[preds_csv],
            output_dir=tmp_path / "out",
            val_jsons=None,
            data_source="synthetic_test",
        )

    exit_code = evaluate_cli_main(
        ["--split", "test", "--preds", str(preds_csv), "--output_dir", str(tmp_path / "out")]
    )
    assert exit_code != 0


def test_evaluate_pipeline_end_to_end_with_tmp_path(tmp_path: Path) -> None:
    """Multi-seed + external model CSV evaluation writes JSONs, tables, and failure CSV."""
    paths = [f"val/clip_{i:02d}.avi" for i in range(20)]
    labels = [0] * 10 + [1] * 10

    preds_s0 = tmp_path / "preds_test_cata_seed0.csv"
    preds_s1 = tmp_path / "preds_test_cata_seed1.csv"
    preds_vm = tmp_path / "preds_test_videomae.csv"

    pd.DataFrame(
        {"path": paths, "label": labels, "score": [0.15] * 9 + [0.8] + [0.2] + [0.85] * 9}
    ).to_csv(preds_s0, index=False)
    pd.DataFrame(
        {"path": paths, "label": labels, "score": [0.20] * 10 + [0.75] * 10}
    ).to_csv(preds_s1, index=False)
    pd.DataFrame(
        {"path": paths, "label": labels, "score": [0.30] * 8 + [0.7, 0.6] + [0.4, 0.4] + [0.8] * 8}
    ).to_csv(preds_vm, index=False)

    val_json = tmp_path / "val_cata.json"
    val_json.write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")

    out_dir = tmp_path / "results"
    summary = evaluate_predictions(
        split="test",
        preds_paths=[preds_s0, preds_s1, preds_vm],
        output_dir=out_dir,
        val_jsons=[val_json],
        data_source="synthetic_eval_test",
        n_resamples=200,
        seed=42,
    )

    assert (out_dir / "metrics_cata_seed0.json").is_file()
    assert (out_dir / "metrics_cata_seed1.json").is_file()
    assert (out_dir / "metrics_videomae.json").is_file()
    assert Path(summary["table_csv"]).is_file()
    assert Path(summary["table_md"]).is_file()
    assert Path(summary["failure_csv"]).is_file()

    metrics_payload = json.loads(
        (out_dir / "metrics_videomae.json").read_text(encoding="utf-8")
    )
    assert metrics_payload["data_source"] == "synthetic_eval_test"
    assert metrics_payload["threshold"] == pytest.approx(0.5)

    table_df = pd.read_csv(summary["table_csv"])
    assert set(table_df["model"]) == {"cata", "videomae"}
    assert int(table_df.loc[table_df["model"] == "cata", "num_seeds"].iloc[0]) == 2
    assert "Pairwise Exact McNemar Tests" in Path(summary["table_md"]).read_text(
        encoding="utf-8"
    )


def test_dual_operating_points_with_nested_kaggle_json_and_val_preds(tmp_path: Path) -> None:
    """Supports nested `val.threshold` JSON plus `--val_preds` for max balanced accuracy."""
    paths = [f"clip_{i:02d}.avi" for i in range(20)]
    labels = [0] * 14 + [1] * 6
    val_scores = np.array([0.1] * 12 + [0.42, 0.44] + [0.46, 0.48] + [0.85] * 4)
    test_scores = np.array([0.12] * 12 + [0.40, 0.45] + [0.47, 0.49] + [0.88] * 4)

    val_csv = tmp_path / "preds_val_attn_seed0.csv"
    test_csv = tmp_path / "preds_test_attn_seed0.csv"
    pd.DataFrame({"path": paths, "label": labels, "score": val_scores}).to_csv(
        val_csv, index=False
    )
    pd.DataFrame({"path": paths, "label": labels, "score": test_scores}).to_csv(
        test_csv, index=False
    )

    thr_f1 = choose_threshold_max_f1(labels, val_scores)
    thr_bacc = choose_threshold_max_balanced_accuracy(labels, val_scores)
    kaggle_json = tmp_path / "e1_attn_seed0.json"
    kaggle_json.write_text(json.dumps({"val": {"threshold": thr_f1}}), encoding="utf-8")

    out_dir = tmp_path / "results_dual"
    summary = evaluate_predictions(
        split="test",
        preds_paths=[test_csv],
        output_dir=out_dir,
        val_jsons=[kaggle_json],
        val_preds=[val_csv],
        data_source="synthetic_dual_op",
        n_resamples=100,
    )

    metrics_payload = json.loads(
        (out_dir / "metrics_attn_seed0.json").read_text(encoding="utf-8")
    )
    assert metrics_payload["headline_metric"] == "auc"
    assert metrics_payload["threshold"] == pytest.approx(thr_f1)
    assert metrics_payload["threshold_max_bal_acc"] == pytest.approx(thr_bacc)
    assert "max_f1" in metrics_payload["operating_points"]
    assert "max_bal_acc" in metrics_payload["operating_points"]

    table_df = pd.read_csv(summary["table_csv"])
    assert np.isfinite(float(table_df.loc[0, "bacc_op_bal_acc_mean"]))
    assert "AUC (Headline)" in Path(summary["table_md"]).read_text(encoding="utf-8")


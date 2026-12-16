"""Classification metrics, validation threshold selection, bootstrap CIs, and McNemar test.

Important protocol note (CONTEXT.md section 10 & 12):
`choose_threshold_max_f1` must ONLY be called on validation predictions.
Held-out test evaluation must use the fixed threshold chosen on validation.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _to_1d_arrays(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce labels and scores into matching 1-D NumPy arrays."""
    y_true = np.asarray(labels, dtype=np.int64).ravel()
    y_score = np.asarray(scores, dtype=np.float64).ravel()
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError(
            f"Length mismatch: labels ({y_true.shape[0]}) != scores ({y_score.shape[0]})."
        )
    if y_true.shape[0] == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    return y_true, y_score


def compute_classification_metrics(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and 2x2 confusion matrix."""
    y_true, y_score = _to_1d_arrays(labels, scores)
    y_pred = (y_score >= float(threshold)).astype(np.int64)

    auc = (
        float(roc_auc_score(y_true, y_score))
        if len(np.unique(y_true)) >= 2
        else float("nan")
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": auc,
        "confusion_matrix": cm,
        "threshold": float(threshold),
        "num_samples": int(y_true.shape[0]),
    }


def choose_threshold_max_f1(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> float:
    """Select the threshold maximizing F1 score (use on validation split ONLY)."""
    y_true, y_score = _to_1d_arrays(labels, scores)
    candidates = np.unique(np.concatenate([np.unique(y_score), np.array([0.5])]))

    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        preds = (y_score >= thr).astype(np.int64)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1 or (
            np.isclose(f1, best_f1) and abs(float(thr) - 0.5) < abs(best_thr - 0.5)
        ):
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def choose_threshold_max_balanced_accuracy(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> float:
    """Select the threshold maximizing balanced accuracy (use on validation split ONLY)."""
    y_true, y_score = _to_1d_arrays(labels, scores)
    candidates = np.unique(np.concatenate([np.unique(y_score), np.array([0.5])]))

    best_thr = 0.5
    best_bacc = -1.0
    for thr in candidates:
        preds = (y_score >= thr).astype(np.int64)
        bacc = float(balanced_accuracy_score(y_true, preds))
        if bacc > best_bacc or (
            np.isclose(bacc, best_bacc) and abs(float(thr) - 0.5) < abs(best_thr - 0.5)
        ):
            best_bacc = bacc
            best_thr = float(thr)
    return best_thr


def bootstrap_ci(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute percentile bootstrap confidence intervals for accuracy and ROC-AUC."""
    y_true, y_score = _to_1d_arrays(labels, scores)
    n = y_true.shape[0]
    y_pred = (y_score >= float(threshold)).astype(np.int64)

    point_acc = float(accuracy_score(y_true, y_pred))
    point_auc = (
        float(roc_auc_score(y_true, y_score))
        if len(np.unique(y_true)) >= 2
        else float("nan")
    )

    rng = np.random.default_rng(seed)
    acc_samples: list[float] = []
    auc_samples: list[float] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ys = y_score[idx]

        acc_samples.append(float(accuracy_score(yt, yp)))
        # Skip single-class resamples so ROC-AUC remains well-defined.
        if len(np.unique(yt)) >= 2:
            auc_samples.append(float(roc_auc_score(yt, ys)))

    alpha = (1.0 - ci) / 2.0
    lo_q = 100.0 * alpha
    hi_q = 100.0 * (1.0 - alpha)

    acc_low, acc_high = np.percentile(acc_samples, [lo_q, hi_q])
    if auc_samples:
        auc_low, auc_high = np.percentile(auc_samples, [lo_q, hi_q])
    else:
        auc_low, auc_high = float("nan"), float("nan")

    return {
        "accuracy": {
            "point": point_acc,
            "low": float(acc_low),
            "high": float(acc_high),
        },
        "auc": {
            "point": point_auc,
            "low": float(auc_low),
            "high": float(auc_high),
        },
    }


def mcnemar_exact_test(
    labels: Sequence[int] | np.ndarray,
    preds_a: Sequence[int] | np.ndarray,
    preds_b: Sequence[int] | np.ndarray,
) -> dict[str, float | int]:
    """Run an exact two-sided McNemar test on paired binary predictions.

    Counts discordant pairs on the same clips:
      - ``b``: model A correct and model B incorrect.
      - ``c``: model A incorrect and model B correct.
    Uses ``scipy.stats.binomtest`` on ``min(b, c)`` out of ``b + c`` trials.
    """
    y_true = np.asarray(labels, dtype=np.int64).ravel()
    pa = np.asarray(preds_a, dtype=np.int64).ravel()
    pb = np.asarray(preds_b, dtype=np.int64).ravel()

    if not (y_true.shape == pa.shape == pb.shape):
        raise ValueError(
            f"Shape mismatch in McNemar test: {y_true.shape}, {pa.shape}, {pb.shape}."
        )

    a_correct = pa == y_true
    b_correct = pb == y_true
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    n_disc = b + c

    if n_disc == 0:
        p_val = 1.0
    else:
        res = binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)

    return {"b": b, "c": c, "p_value": p_val}


def aggregate_seed_metrics(
    seed_metrics: Sequence[Mapping[str, Any]],
    keys: Sequence[str] = (
        "auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
    ),
) -> dict[str, dict[str, float]]:
    """Aggregate scalar metrics across random seeds into mean and std."""
    if not seed_metrics:
        raise ValueError("seed_metrics cannot be empty.")

    aggregated: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = np.array(
            [float(m.get(key, float("nan"))) for m in seed_metrics],
            dtype=np.float64,
        )
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            aggregated[key] = {"mean": float("nan"), "std": float("nan")}
        else:
            ddof = 1 if len(valid) > 1 else 0
            aggregated[key] = {
                "mean": float(np.mean(valid)),
                "std": float(np.std(valid, ddof=ddof)),
            }
    return aggregated


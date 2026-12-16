"""Failure-case, attention-motion correlation, and temporal deletion analysis."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import torch
import torch.nn as nn


def build_failure_table(
    paths: Sequence[str],
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
    mean_motion: Sequence[float] | np.ndarray | None = None,
    top_k: int = 10,
) -> pd.DataFrame:
    """Return top-k false positives and top-k false negatives sorted by severity."""
    y_true = np.asarray(labels, dtype=np.int64).ravel()
    y_score = np.asarray(scores, dtype=np.float64).ravel()
    path_list = [str(p) for p in paths]

    if not (len(path_list) == len(y_true) == len(y_score)):
        raise ValueError("paths, labels, and scores must have equal length.")

    if mean_motion is None:
        motion_vals = np.full(len(path_list), np.nan, dtype=np.float64)
    else:
        motion_vals = np.asarray(mean_motion, dtype=np.float64).ravel()
        if len(motion_vals) != len(path_list):
            raise ValueError("mean_motion must match paths length.")

    y_pred = (y_score >= float(threshold)).astype(np.int64)

    df = pd.DataFrame(
        {
            "path": path_list,
            "label": y_true,
            "score": y_score,
            "pred": y_pred,
            "threshold": float(threshold),
            "mean_motion": motion_vals,
        }
    )

    # Worst FPs have highest abnormal score on normal clips; worst FNs have lowest score on positive clips.
    fps = df[(df["label"] == 0) & (df["pred"] == 1)].sort_values(
        "score", ascending=False
    ).head(top_k).copy()
    fps.insert(0, "failure_type", "FP")

    fns = df[(df["label"] == 1) & (df["pred"] == 0)].sort_values(
        "score", ascending=True
    ).head(top_k).copy()
    fns.insert(0, "failure_type", "FN")

    cols = ["failure_type", "path", "label", "score", "threshold", "mean_motion"]
    combined = pd.concat([fps[cols], fns[cols]], ignore_index=True)
    return combined


def compute_attention_motion_correlation(
    attn_weights: np.ndarray,
    motion: np.ndarray,
) -> dict[str, float | int]:
    """Compute mean Pearson correlation between clip attention weights and motion energy."""
    attn = np.asarray(attn_weights, dtype=np.float64)
    mot = np.asarray(motion, dtype=np.float64)
    if attn.shape != mot.shape or attn.ndim != 2:
        raise ValueError(
            f"Expected matching 2D arrays [N, T], got {attn.shape} and {mot.shape}."
        )

    correlations: list[float] = []
    for i in range(attn.shape[0]):
        a_i = attn[i]
        m_i = mot[i]
        # Pearson r is undefined when either sequence has zero variance.
        if np.std(a_i) < 1e-12 or np.std(m_i) < 1e-12:
            continue
        r, _ = pearsonr(a_i, m_i)
        if not np.isnan(r):
            correlations.append(float(r))

    if not correlations:
        return {"mean_pearson_r": float("nan"), "std_pearson_r": float("nan"), "num_valid_clips": 0}

    arr = np.array(correlations, dtype=np.float64)
    return {
        "mean_pearson_r": float(np.mean(arr)),
        "std_pearson_r": float(np.std(arr, ddof=1 if len(arr) > 1 else 0)),
        "num_valid_clips": int(len(arr)),
    }


def temporal_deletion_test(
    model: nn.Module,
    feats: torch.Tensor,
    motion: torch.Tensor,
    *,
    device: str | None = None,
    top_k: int = 3,
    num_random_draws: int = 3,
    seed: int = 42,
) -> dict[str, float | int]:
    """Measure score drop when top-k attended frames vs k random frames are ablated.

    Selected frames are replaced by each clip's mean feature vector across time.
    Compare mean score drop for top-k attended frames against `num_random_draws`
    random baselines (CONTEXT.md section 13 / Experiment E6).
    """
    if feats.ndim != 3 or motion.shape != feats.shape[:2]:
        raise ValueError(
            f"Expected feats [N, T, D] and motion [N, T], got {tuple(feats.shape)} and {tuple(motion.shape)}."
        )
    n_clips, num_frames, _ = feats.shape
    if not (1 <= top_k <= num_frames):
        raise ValueError(f"top_k={top_k} must be in [1, {num_frames}].")

    resolved_device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(resolved_device)
    model.eval()

    feats_dev = feats.to(resolved_device)
    motion_dev = motion.to(resolved_device)

    with torch.no_grad():
        orig_logits, attn = model(feats_dev, motion_dev)
        if attn is None:
            raise ValueError("temporal_deletion_test requires a model returning attention weights.")
        orig_probs = torch.sigmoid(orig_logits).detach().cpu().numpy()

    clip_means = feats_dev.mean(dim=1)  # [N, D]
    top_indices = torch.topk(attn, k=top_k, dim=1).indices  # [N, top_k]

    feats_top_ablated = feats_dev.clone()
    for i in range(n_clips):
        feats_top_ablated[i, top_indices[i]] = clip_means[i]

    with torch.no_grad():
        top_logits, _ = model(feats_top_ablated, motion_dev)
        top_probs = torch.sigmoid(top_logits).detach().cpu().numpy()

    drop_top = orig_probs - top_probs

    rng = np.random.default_rng(seed)
    rand_drops = np.zeros((num_random_draws, n_clips), dtype=np.float64)
    for draw_idx in range(num_random_draws):
        feats_rand = feats_dev.clone()
        for i in range(n_clips):
            rand_idx = rng.choice(num_frames, size=top_k, replace=False)
            feats_rand[i, rand_idx] = clip_means[i]

        with torch.no_grad():
            rand_logits, _ = model(feats_rand, motion_dev)
            rand_probs = torch.sigmoid(rand_logits).detach().cpu().numpy()
        rand_drops[draw_idx] = orig_probs - rand_probs

    mean_drop_top = float(np.mean(drop_top))
    mean_drop_rand = float(np.mean(rand_drops))

    return {
        "top_k": int(top_k),
        "num_random_draws": int(num_random_draws),
        "mean_orig_score": float(np.mean(orig_probs)),
        "mean_drop_top_k": mean_drop_top,
        "mean_drop_random": mean_drop_rand,
        "drop_gap": float(mean_drop_top - mean_drop_rand),
    }


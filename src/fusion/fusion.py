"""Logistic-regression fusion over UniGuard expert scores (Tier 1 / Tier 2).

Features (in fixed order):
    [own_violence_score, pretrained_violence_score, max_distress_score,
     motion_summary, person_count]

Design choices (viva notes):
1. Missing experts: Different datasets/clips may lack an expert (e.g. no pose
   on a distant shot, or Tier 1 running without Tier 2's own_violence_score).
   We represent missingness with NaN / boolean availability masks and train a
   separate StandardScaler + LogisticRegression pipeline per observed
   available-feature bitmask. At inference time, if an unseen mask appears,
   we fall back to the trained sub-model with the largest subset of available
   features.
2. No CV leakage: Standardization (`StandardScaler`) is wrapped inside an
   `sklearn.pipeline.Pipeline` fit strictly inside each grouped CV fold.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES: tuple[str, ...] = (
    "own_violence_score",
    "pretrained_violence_score",
    "max_distress_score",
    "motion_summary",
    "person_count",
)


def mask_to_key(mask_row: np.ndarray) -> str:
    """Convert a boolean availability vector `[D]` into a bitstring key like `'10111'`."""
    return "".join("1" if bool(v) else "0" for v in mask_row)


def compute_feature_mask(X: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Return boolean availability mask `[N, D]` combining `mask` and finite checks."""
    finite_mask = np.isfinite(X)
    if mask is None:
        return finite_mask
    explicit = np.asarray(mask, dtype=bool)
    if explicit.shape != X.shape:
        raise ValueError(f"Mask shape {explicit.shape} != X shape {X.shape}.")
    return finite_mask & explicit


def _make_pipeline(seed: int = 42, c_reg: float = 1.0) -> Pipeline:
    """Build leakage-free StandardScaler + LogisticRegression pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=c_reg,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


class FusionModel:
    """Mask-aware logistic regression fusion predicting `P(abnormal)`."""

    def __init__(self, seed: int = 42, c_reg: float = 1.0) -> None:
        self.seed = seed
        self.c_reg = c_reg
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        self.models: dict[str, Pipeline] = {}
        self.active_indices: dict[str, list[int]] = {}

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> "FusionModel":
        """Fit one pipeline per unique available-feature mask present in `(X, mask)`."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected X of shape [N, {len(self.feature_names)}], got {X_arr.shape}."
            )
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of rows.")

        avail = compute_feature_mask(X_arr, mask)
        keys = np.array([mask_to_key(row) for row in avail])
        self.models.clear()
        self.active_indices.clear()

        for key in sorted(set(keys.tolist())):
            cols = [i for i, ch in enumerate(key) if ch == "1"]
            if not cols:
                raise ValueError("Sample has all fusion features missing.")
            row_idx = np.where(keys == key)[0]
            y_sub = y_arr[row_idx]
            if len(np.unique(y_sub)) < 2:
                raise ValueError(
                    f"Feature mask '{key}' subset has only one class; cannot fit logistic regression."
                )
            pipe = _make_pipeline(seed=self.seed, c_reg=self.c_reg)
            pipe.fit(X_arr[row_idx][:, cols], y_sub)
            self.models[key] = pipe
            self.active_indices[key] = cols

        return self

    def _select_model_key(self, sample_mask_key: str) -> str:
        """Return exact matching mask key or largest subset model key available."""
        if sample_mask_key in self.models:
            return sample_mask_key

        sample_cols = {i for i, ch in enumerate(sample_mask_key) if ch == "1"}
        best_key: str | None = None
        best_len = -1
        for candidate_key, cols in self.active_indices.items():
            if set(cols).issubset(sample_cols) and len(cols) > best_len:
                best_key = candidate_key
                best_len = len(cols)

        if best_key is None:
            raise KeyError(
                f"No trained fusion sub-model is compatible with available mask '{sample_mask_key}'."
            )
        return best_key

    def predict_proba(
        self,
        X: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict `P(abnormal)` in `[0, 1]` for each row, routing by feature mask."""
        if not self.models:
            raise RuntimeError("FusionModel must be fitted before calling predict_proba.")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected X of shape [N, {len(self.feature_names)}], got {X_arr.shape}."
            )

        avail = compute_feature_mask(X_arr, mask)
        probs = np.zeros(X_arr.shape[0], dtype=np.float64)
        routed_keys = [self._select_model_key(mask_to_key(row)) for row in avail]

        for model_key in set(routed_keys):
            row_idx = [i for i, rk in enumerate(routed_keys) if rk == model_key]
            cols = self.active_indices[model_key]
            p_pos = self.models[model_key].predict_proba(X_arr[row_idx][:, cols])[:, 1]
            probs[row_idx] = p_pos

        return probs

    def export_metadata(self, data_source: str) -> dict[str, Any]:
        """Return JSON-serializable coefficients, scalers, and feature lists."""
        submodels_info: dict[str, Any] = {}
        for key, pipe in self.models.items():
            cols = self.active_indices[key]
            scaler: StandardScaler = pipe.named_steps["scaler"]
            clf: LogisticRegression = pipe.named_steps["clf"]
            active_names = [self.feature_names[i] for i in cols]
            submodels_info[key] = {
                "features": active_names,
                "coefficients": {
                    name: float(coef)
                    for name, coef in zip(active_names, clf.coef_.ravel())
                },
                "intercept": float(clf.intercept_[0]),
                "scaler_mean": {
                    name: float(m) for name, m in zip(active_names, scaler.mean_)
                },
                "scaler_scale": {
                    name: float(s) for name, s in zip(active_names, scaler.scale_)
                },
            }
        return {
            "data_source": data_source,
            "feature_names": list(self.feature_names),
            "submodels": submodels_info,
        }

    def save(
        self,
        model_path: Path | str,
        json_path: Path | str,
        *,
        data_source: str,
    ) -> None:
        """Persist fitted pipelines via joblib and metadata/coefficients via JSON."""
        m_path = Path(model_path)
        j_path = Path(json_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        j_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, m_path)
        j_path.write_text(
            json.dumps(self.export_metadata(data_source=data_source), indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, model_path: Path | str) -> "FusionModel":
        """Load a persisted `FusionModel`."""
        loaded = joblib.load(Path(model_path))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected FusionModel, got {type(loaded).__name__}.")
        return loaded


def grouped_kfold_oof(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[Any] | np.ndarray,
    *,
    mask: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
    c_reg: float = 1.0,
    paths: Sequence[str] | None = None,
    output_dir: Path | str | None = None,
    data_source: str = "fusion_grouped_cv",
) -> dict[str, Any]:
    """Run grouped k-fold CV with standardization strictly inside each fold.

    Saves out-of-fold predictions (`oof_preds.csv`), final full-fit model
    (`fusion_model.joblib`), and coefficients/features JSON (`fusion_model.json`)
    when `output_dir` is provided.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64).ravel()
    grp_arr = np.asarray(groups).ravel()
    avail = compute_feature_mask(X_arr, mask)

    if not (X_arr.shape[0] == y_arr.shape[0] == grp_arr.shape[0]):
        raise ValueError("X, y, and groups must have identical row counts.")

    n_groups = len(set(grp_arr.tolist()))
    effective_splits = min(n_splits, n_groups)
    if effective_splits < 2:
        raise ValueError(f"Need at least 2 distinct groups for grouped CV, got {n_groups}.")

    # Prefer StratifiedGroupKFold when enough groups per class exist; else GroupKFold.
    try:
        splitter = StratifiedGroupKFold(n_splits=effective_splits)
        splits = list(splitter.split(X_arr, y_arr, grp_arr))
    except ValueError:
        splitter_fallback = GroupKFold(n_splits=effective_splits)
        splits = list(splitter_fallback.split(X_arr, y_arr, grp_arr))

    oof_scores = np.full(X_arr.shape[0], np.nan, dtype=np.float64)
    fold_ids = np.full(X_arr.shape[0], -1, dtype=int)

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        fold_model = FusionModel(seed=seed, c_reg=c_reg)
        fold_model.fit(X_arr[tr_idx], y_arr[tr_idx], mask=avail[tr_idx])
        oof_scores[val_idx] = fold_model.predict_proba(X_arr[val_idx], mask=avail[val_idx])
        fold_ids[val_idx] = fold_idx

    full_model = FusionModel(seed=seed, c_reg=c_reg).fit(X_arr, y_arr, mask=avail)

    sample_paths = (
        list(paths) if paths is not None else [f"sample_{i:04d}" for i in range(len(y_arr))]
    )
    oof_df = pd.DataFrame(
        {
            "path": sample_paths,
            "group": grp_arr,
            "fold": fold_ids,
            "label": y_arr,
            "score": oof_scores,
            "mask_key": [mask_to_key(r) for r in avail],
        }
    )

    result: dict[str, Any] = {
        "data_source": data_source,
        "n_splits": effective_splits,
        "oof_df": oof_df,
        "model": full_model,
        "metadata": full_model.export_metadata(data_source=data_source),
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        oof_csv = out / "oof_preds.csv"
        oof_df.to_csv(oof_csv, index=False)
        full_model.save(
            out / "fusion_model.joblib",
            out / "fusion_model.json",
            data_source=data_source,
        )
        result["oof_csv"] = str(oof_csv)
        result["model_json"] = str(out / "fusion_model.json")

    return result


"""Category-wise fusion: learned fusion for violence only, combined with the fall rule by maximum.

The violence experts carry little information about falls, so one shared set of weights let them
move the fall result. Here they cannot: P(abnormal) = max(P(violence), fall score).
Takes the same five-column input as FusionModel; motion and person count are ignored.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

OWN, PRETRAINED, FALL = 0, 1, 2


def log_odds(p: np.ndarray) -> np.ndarray:
    """Logit, clipped, so scores bunched near 0 or 1 keep their spread."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class CategoryFusion:
    """Logistic regression on the two violence log-odds, then max with the fall score."""

    def __init__(self) -> None:
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CategoryFusion":
        """Fit on violence clips only."""
        self.clf.fit(log_odds(np.asarray(X)[:, [OWN, PRETRAINED]]), y)
        return self

    def violence_proba(self, X: np.ndarray) -> np.ndarray:
        """P(violence) per row."""
        return self.clf.predict_proba(log_odds(np.asarray(X)[:, [OWN, PRETRAINED]]))[:, 1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(abnormal) per row."""
        return np.maximum(self.violence_proba(X), np.nan_to_num(np.asarray(X, dtype=np.float64)[:, FALL]))

    @staticmethod
    def load(path: Path | str) -> "CategoryFusion":
        model = joblib.load(path)
        if not isinstance(model, CategoryFusion):
            raise TypeError(f"Expected CategoryFusion, got {type(model).__name__}.")
        return model


class VideoMAEOrFall:
    """P(abnormal) = max(fine-tuned VideoMAE violence score, fall score).

    Replaces learned fusion: on validation the fine-tuned model alone (AUC 0.991) beat fusion with
    our BiLSTM head (0.978). Same five-column input as the other fusion models.
    """

    name = "videomae_or_fall"

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=np.float64))
        return np.maximum(X[:, PRETRAINED], X[:, FALL])

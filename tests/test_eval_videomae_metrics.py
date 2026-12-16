"""Synthetic-data test for `scripts/eval_videomae_metrics.py`."""

from __future__ import annotations

import pandas as pd

from scripts.eval_videomae_metrics import summarise


def _preds(scores: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"path": [f"v/c{i}_0.avi" for i in range(len(scores))],
                         "label": [0, 0, 0, 1, 1, 1], "score": scores})


def test_thresholds_come_from_validation_only() -> None:
    val = _preds([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    test = _preds([0.1, 0.2, 0.75, 0.4, 0.8, 0.9])
    out = summarise(val, test)
    assert out["test"]["maxF1"]["threshold"] == out["val"]["maxF1"]["threshold"] == 0.5  # tie on F1: the value nearest 0.5 wins
    assert out["val"]["maxF1"]["accuracy"] == 1.0
    assert out["test"]["maxF1"]["confusion_matrix"] == [[2, 1], [1, 2]]
    assert out["gate"]["val_auc_at_least_0.70"] is True
    assert out["gate"]["leak_flag_over_0.05"] is True

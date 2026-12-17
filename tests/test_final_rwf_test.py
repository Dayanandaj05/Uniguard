"""Metric summary of the final test, on synthetic rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.final_rwf_test import counts, summarise


def test_counts_and_summary() -> None:
    y = np.array([0, 0, 1, 1])
    assert counts(y, np.array([False, True, True, False]))["confusion_matrix"] == [[1, 1], [1, 1]]
    score = [0.1, 0.2, 0.8, 0.9]
    df = pd.DataFrame({"label": y, "baseline": score, "finetuned": score, "cata": score,
                       "videomae_finetuned": score, "violence_alert": [False, False, True, True],
                       "distress_alert": [False] * 4, "suspicious_alert": [False] * 4,
                       "any_alert": [False, False, True, True]})
    res = summarise(df, deployed_threshold=0.85)
    assert res["scorers"]["cata"]["recall"] == 1.0
    assert res["scorers"]["cata_deployed_threshold"]["recall"] == 0.5
    assert res["pipeline"]["violence_alert"]["accuracy"] == 1.0
    assert res["pipeline"]["distress_alert"]["recall"] == 0.0

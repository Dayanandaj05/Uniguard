"""Synthetic tests for fusion feature helpers and the adopt/reject comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.fusion_features import person_count
from scripts.train_fusion import evaluate


def test_person_count_is_per_frame_maximum() -> None:
    b = [0, 0, 1, 1]
    assert person_count([[b, b, None], [None, b, None], [None, None, b]]) == 2
    assert person_count([]) == 0


def test_fusion_adopted_when_max_rule_misses_the_signal() -> None:
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 60)
    df = pd.DataFrame({"path": [f"p{i}" for i in range(120)], "group": [f"g{i // 2}" for i in range(120)],
                       "source": np.where(np.arange(120) < 60, "rwf", "urfd"), "label": y,
                       "own": rng.random(120), "pretrained": y * 0.8 + rng.random(120) * 0.2,
                       "fall": 0.0, "motion": rng.random(120), "person_count": 1})
    out = evaluate(df)
    assert out["adopt_fusion"] is True and out["auc"]["fusion"]["all"] > 0.95

"""Threshold choice under a false-alarm budget."""

from __future__ import annotations

import numpy as np

from scripts.tune_alarms import persistent, threshold_at_budget


def test_budget_is_respected_and_threshold_never_lowered() -> None:
    scores = np.linspace(0, 1, 100)
    t = threshold_at_budget(scores, 0.2)
    assert (scores >= t).sum() == 5
    assert threshold_at_budget(np.zeros(100), 0.2) == 0.2


def test_two_window_rule() -> None:
    assert persistent([0.9]) == 0.9
    assert persistent([0.9, 0.1, 0.8, 0.7]) == 0.7

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fall_more_data import decide, rates


def test_rates():
    y = np.array([1, 1, 0, 0])
    r = rates(y, np.array([0.9, 0.2, 0.6, 0.1]), 0.5)
    assert r["recall"] == 0.5 and r["false_alarm_rate"] == 0.5 and abs(r["auc"] - 0.75) < 1e-9


def _d(le, ca, fa=0.05, auc=0.9):
    return {"le2i_pooled": {"recall": le, "false_alarm_rate": fa}, "cauca": {"recall": ca, "false_alarm_rate": fa, "auc": auc}}


def test_rule():
    a = _d(0.4, 0.4)
    assert decide(a, _d(0.55, 0.5))[0]
    assert not decide(a, _d(0.45, 0.5))[0]                  # mean gain 7.5 points
    assert not decide(a, _d(0.6, 0.6, auc=0.85))[0]         # AUC regression
    assert not decide(a, _d(0.6, 0.6, fa=0.12))[0]          # too many false alarms

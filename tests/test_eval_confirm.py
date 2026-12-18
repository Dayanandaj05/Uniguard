import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_confirm import choose_threshold, decide, rates


def frame():
    # 4 fights (cata all flagged; videomae high on 3), 4 non-fights (cata flags 3; videomae low on 2)
    return pd.DataFrame({"label": [1, 1, 1, 1, 0, 0, 0, 0],
                         "cata": [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1],
                         "videomae": [0.9, 0.8, 0.7, 0.2, 0.9, 0.1, 0.1, 0.1]})


def test_rates_alone_and_combined():
    a, c = rates(frame(), 0.7, None), rates(frame(), 0.7, 0.5)
    assert a["recall"] == 1.0 and a["false_alarm_rate"] == 0.75
    assert c["recall"] == 0.75 and c["false_alarm_rate"] == 0.25


def test_threshold_keeps_recall_within_five_points():
    t = choose_threshold(frame(), 0.7, max_recall_loss=0.25)
    assert rates(frame(), 0.7, t)["recall"] >= 0.75
    assert choose_threshold(frame(), 0.7, max_recall_loss=0.0) <= 0.2   # any veto of a fight is forbidden


def test_decision_requires_all_three_checks():
    alone = {"recall": 0.8, "false_alarm_rate": 0.2}
    good = {"recall": 0.78, "false_alarm_rate": 0.1}
    bad_recall = {"recall": 0.6, "false_alarm_rate": 0.1}
    assert decide(alone, good, alone, good)[0]
    assert not decide(alone, good, alone, bad_recall)[0]
    assert not decide(alone, {"recall": 0.8, "false_alarm_rate": 0.19}, alone, good)[0]

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from suspicious_persistence import person_series, video_score


def test_series_and_run_minimum():
    clip = {"people": [{"1": ["Fighting", 0.9]}, {"1": ["Fighting", 0.2], "2": ["Arson", 0.8]}, {"2": ["Arson", 0.7]}]}
    s = person_series(clip)
    assert s == {"1": [0.9, 0.2, 0.0], "2": [0.0, 0.8, 0.7]}
    assert video_score(list(s.values()), 1) == 0.9
    assert video_score(list(s.values()), 2) == 0.7        # person 2 holds 0.8, 0.7 in consecutive windows
    assert video_score([[0.9]], 2) == 0.0

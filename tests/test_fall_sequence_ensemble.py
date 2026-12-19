import numpy as np
import torch

from src.person.fall_sequence import FallEnsemble, Net, STEPS, sequence

CFG = {"conf_min": 0.3, "fall": {}}


def _track(fall: bool, n=40):
    t = np.zeros((n, 17, 3))
    for f in range(n):
        lie = fall and f > n // 2
        for k, (x, y) in {5: (-1, -2), 6: (1, -2), 11: (-1, 0), 12: (1, 0), 15: (-1, 2), 16: (1, 2)}.items():
            t[f, k] = [100 + (y * 20 if lie else x * 5), 100 + (x * 5 if lie else y * 20), 0.9]
    return t


class _Forest:
    def predict_proba(self, x):
        return np.array([[0.4, 0.6]])


def test_sequence_and_ensemble_average(monkeypatch):
    assert sequence([_track(False)], 10.0, CFG).shape == (4, STEPS)
    assert sequence([np.zeros((5, 17, 3))], 10.0, CFG) is None
    monkeypatch.setattr("src.person.fall_sequence.track_features", lambda *a: np.zeros(9))
    zero = Net()
    for p in zero.parameters():
        torch.nn.init.zeros_(p)                       # logit 0 -> probability 0.5
    ens = FallEnsemble(_Forest(), [zero.state_dict()])
    assert abs(ens.window_score(_track(True), 10.0, CFG) - 0.55) < 1e-6
    assert ens.window_score(np.zeros((5, 17, 3)), 10.0, CFG) is None


def test_pickles_without_cached_nets(tmp_path):
    import joblib
    ens = FallEnsemble(_Forest.__new__(_Forest), [Net().state_dict()])
    ens.nets()
    joblib.dump(ens, tmp_path / "e.joblib")
    assert joblib.load(tmp_path / "e.joblib")._nets is None

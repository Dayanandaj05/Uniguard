import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fall_sequence_model import STEPS, Net, recall_at, sequence, train_cnn


def _clip(n=40, fall=False):
    t = np.zeros((n, 17, 3))
    for f in range(n):
        lie = fall and f > n // 2
        for k, (x, y) in {5: (-1, -2), 6: (1, -2), 11: (-1, 0), 12: (1, 0), 15: (-1, 2), 16: (1, 2)}.items():
            t[f, k] = [100 + (y * 20 if lie else x * 5), 100 + (x * 5 if lie else y * 20), 0.9]
    return {"tracks": [t], "fps": 10.0}


def test_sequence_shape_and_posture_signal():
    cfg = {"conf_min": 0.3}
    up, fall = sequence(_clip(), cfg), sequence(_clip(fall=True), cfg)
    assert up.shape == (4, STEPS) and np.isfinite(fall).all()
    assert fall[0, -1] > up[0, -1] + 0.5          # torso angle ends horizontal


def test_recall_at_budget_and_net_runs():
    r, t = recall_at(np.array([0.9, 0.8, 0.2]), np.linspace(0, 0.6, 100))
    assert abs(r - 2 / 3) < 1e-9 and 0.55 < t < 0.6
    x = np.stack([sequence(_clip(fall=i % 2 == 0), {"conf_min": 0.3}) for i in range(16)])
    net = train_cnn(x, np.array([i % 2 == 0 for i in range(16)]).astype(int), 0)
    assert isinstance(net, Net)

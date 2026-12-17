"""Category fusion on synthetic scores."""

from __future__ import annotations

import numpy as np

from src.fusion.category import CategoryFusion


def test_violence_cannot_lower_a_fall_and_motion_is_ignored() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    X = np.zeros((100, 5))
    X[:, 0] = X[:, 1] = np.clip(y * 0.8 + 0.1 + rng.normal(0, 0.05, 100), 0, 1)
    model = CategoryFusion().fit(X, y)
    quiet = np.array([[0.1, 0.1, 0.9, 0.0, 1]])
    assert model.predict_proba(quiet)[0] >= 0.9
    busy = quiet.copy()
    busy[0, 3:] = 5.0, 20
    assert model.predict_proba(busy)[0] == model.predict_proba(quiet)[0]
    assert model.predict_proba(np.array([[0.9, 0.9, 0.0, 0, 0]]))[0] > 0.5

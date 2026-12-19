import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from person_scene_fusion import logit, oof_fused, recall_at_budget


def test_recall_and_fusion_use_both_scores():
    rng = np.random.default_rng(0)
    y = np.array([0] * 100 + [1] * 100)
    a = rng.normal(size=200) + y * 1.2          # informative
    b = rng.normal(size=200) + y * 1.2          # independent, equally informative
    fused = oof_fused(np.stack([a, b], 1), y, 0)
    assert recall_at_budget(fused, y) > max(recall_at_budget(a, y), recall_at_budget(b, y))
    assert np.allclose(logit(np.array([0.5])), 0)

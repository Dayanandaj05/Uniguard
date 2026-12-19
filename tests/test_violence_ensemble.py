import numpy as np

from src.experts.violence_ensemble import ensemble, load_config, with_ensemble


def test_ensemble_is_logit_mean():
    assert abs(ensemble(0.5, 0.5) - 0.5) < 1e-9
    assert abs(ensemble(0.9, 0.1) - 0.5) < 1e-6          # symmetric opposite opinions cancel
    assert ensemble(0.9, 0.99) > 0.9 > ensemble(0.9, 0.5) > 0.5


def test_wrapper_scores_each_window_once_and_keeps_attention():
    calls = []

    def violence(i):
        return 0.8, np.arange(3.0)

    violence.frames = lambda i: [np.zeros((2, 2, 3))]
    violence.bounds = [(0, 10), (5, 15)]
    wrapped = with_ensemble(violence, lambda frames: calls.append(1) or 0.99)
    s1, a1 = wrapped(0)
    wrapped(0)
    assert len(calls) == 1 and s1 > 0.8 and (a1 == np.arange(3.0)).all() and wrapped.bounds == violence.bounds


def test_config_off_by_default(tmp_path):
    assert load_config(tmp_path / "missing.json") is None
    (tmp_path / "c.json").write_text('{"enabled": false}')
    assert load_config(tmp_path / "c.json") is None

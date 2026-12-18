import json

import numpy as np

from src.experts.violence_confirm import gate, load_config, with_confirmation


def test_gate_only_touches_flagged_windows_below_confirm():
    assert gate(0.4, 0.0, t1=0.7, t_confirm=0.5) == 0.4      # CATA did not flag: unchanged, VideoMAE irrelevant
    assert gate(0.9, 0.8, t1=0.7, t_confirm=0.5) == 0.9      # confirmed
    assert gate(0.9, 0.2, t1=0.7, t_confirm=0.5) == 0.35     # vetoed: lowered to half of t1
    assert gate(0.9, None, t1=0.7, t_confirm=0.5) == 0.9     # no second opinion available: CATA stands


def _violence(scores):
    def v(i):
        return scores[i], np.zeros(16)
    v.frames = lambda i: [np.zeros((4, 4, 3))] * 16
    v.name = "CATA"
    v.bounds = [(0, 1)] * len(scores)
    return v


def test_wrapper_calls_confirm_only_when_cata_flags_and_caches():
    calls = []

    def confirm(frames):
        calls.append(1)
        return 0.1

    w = with_confirmation(_violence([0.2, 0.9]), confirm, t1=0.7, t_confirm=0.5)
    assert w(0)[0] == 0.2 and not calls
    assert w(1)[0] == 0.35 and len(calls) == 1
    w(1)
    assert len(calls) == 1
    assert w.name.endswith("VideoMAE confirmation") and w.bounds == [(0, 1), (0, 1)]


def test_config_off_or_missing_means_no_confirmation(tmp_path):
    assert load_config(tmp_path / "none.json") is None
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"enabled": False, "t_confirm": 0.5}))
    assert load_config(p) is None
    p.write_text(json.dumps({"enabled": True, "t_confirm": 0.5}))
    assert load_config(p)["t_confirm"] == 0.5

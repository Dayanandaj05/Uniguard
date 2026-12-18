import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rwf_duplicate_check import group_of, is_near_duplicate, nearest_duplicates


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_rule_needs_both_conditions():
    assert is_near_duplicate(0.97, 4)
    assert not is_near_duplicate(0.97, 30)   # similar scene, different pixels
    assert not is_near_duplicate(0.80, 0)    # same hash is impossible without similar features, but both are required


def test_group_strips_last_number_only():
    assert group_of("abc_def_3.avi") == "abc_def"
    assert group_of("xyz_1_2.avi") == "xyz_1"


def test_finds_planted_duplicate_and_ignores_distinct():
    rng = np.random.default_rng(0)
    ref_f = unit(rng.normal(size=(20, 16)))
    ref_h = rng.random((20, 8, 64)) > 0.5
    q_f = np.vstack([ref_f[3] + 0.01 * rng.normal(size=16), unit(rng.normal(size=16))])
    q_f = unit(q_f)
    q_h = np.stack([ref_h[3].copy(), rng.random((8, 64)) > 0.5])
    res = nearest_duplicates(q_f, ref_f, q_h, ref_h)
    assert res[0]["near_duplicate"] and res[0]["neighbour"] == 3
    assert not res[1]["near_duplicate"]


def test_baseline_skips_own_group():
    f = unit(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    h = np.zeros((3, 8, 64), dtype=bool)
    groups = ["a", "a", "b"]
    res = nearest_duplicates(f, f, h, h, groups, groups)
    assert res[0]["neighbour"] == 2 and not res[0]["near_duplicate"]

"""E5 helpers on synthetic data only (tmp_path)."""
import csv

import numpy as np
import pytest

from scripts.extract_backbone_features import read_rows
from scripts.train_violence_backbones import align, fit, verdict


def test_align_reorders_and_rejects_missing():
    feats = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
    out = align(np.array(["b", "a", "c"]), feats, ["a", "b"])
    assert np.array_equal(out[0], feats[1]) and np.array_equal(out[1], feats[0])
    with pytest.raises(ValueError):
        align(np.array(["a"]), feats[:1], ["a", "zzz"])


def test_verdict_follows_the_declared_rule():
    assert verdict(0.95, [0.94, 0.95, 0.96], live=0.912) == "adoptable"
    assert verdict(0.95, [0.90, 0.99, 0.96], live=0.912) == "promising"  # one seed below the live model
    assert verdict(0.91, [0.91, 0.91, 0.91], live=0.912) == "promising"
    assert verdict(0.85, [0.85, 0.85, 0.85], live=0.912) == "rejected"


def test_read_rows_only_train_and_val_and_refuses_other_folders(tmp_path):
    def write(rows):
        p = tmp_path / "split.csv"
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["path", "label", "group", "split"])
            w.writeheader()
            w.writerows(rows)
        return p

    ok = write([{"path": "train/Fight/a.avi", "label": 1, "group": "a", "split": "train"},
                {"path": "train/Fight/b.avi", "label": 1, "group": "b", "split": "val"},
                {"path": "val/Fight/c.avi", "label": 1, "group": "c", "split": "test"}])
    assert [r["path"] for r in read_rows(ok)] == ["train/Fight/a.avi", "train/Fight/b.avi"]
    bad = write([{"path": "val/Fight/c.avi", "label": 1, "group": "c", "split": "val"}])
    with pytest.raises(SystemExit):
        read_rows(bad)


def test_fit_learns_a_separable_signal():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 60, dtype=np.float32)
    X = rng.normal(size=(120, 16, 8)).astype(np.float32)
    X[y == 1, :, 0] += 3.0
    M = rng.normal(size=(120, 16)).astype(np.float32)
    tr = np.arange(120) < 90
    r = fit(X, M, y, tr, ~tr, "attn", seed=0, epochs=8)
    assert r["val"]["auc"] > 0.95

"""Safeguard tests ensuring `scripts/train_violence.py` never accesses the test split."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.train_violence import load_rwf_train_val

TRAIN_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train_violence.py"


def test_train_violence_script_never_references_test_split_in_source() -> None:
    """Static AST check: no string literals or identifiers reference a test split."""
    source = TRAIN_SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(TRAIN_SCRIPT_PATH))

    string_literals = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]

    forbidden_substrings = ("test.npz", "val.npz", "test_split", "official_val")
    for literal in string_literals:
        lowered = literal.lower()
        assert lowered != "test", "Found literal 'test' in train_violence.py"
        for forbidden in forbidden_substrings:
            assert forbidden not in lowered, (
                f"Forbidden test-split reference '{forbidden}' in string literal {literal!r}"
            )


def test_load_rwf_train_val_ignores_any_test_rows_in_split_csv(tmp_path: Path) -> None:
    """Behavioral check: even if `rwf_split.csv` has `split == 'test'`, loader ignores it."""
    feats = np.zeros((4, 16, 1280), dtype=np.float32)
    motion = np.zeros((4, 16), dtype=np.float32)
    labels = np.array([0, 1, 0, 1], dtype=np.int64)
    paths = np.array(["train/NonFight/a.avi", "train/Fight/b.avi", "train/NonFight/c.avi", "train/Fight/d.avi"])

    npz_path = tmp_path / "train.npz"
    np.savez(npz_path, feats=feats, motion=motion, labels=labels, paths=paths)

    split_csv = tmp_path / "rwf_split.csv"
    pd.DataFrame(
        [
            {"path": "train/NonFight/a.avi", "split": "train"},
            {"path": "train/Fight/b.avi", "split": "train"},
            {"path": "train/NonFight/c.avi", "split": "val"},
            {"path": "train/Fight/d.avi", "split": "val"},
            # Poisoned test row whose path does not exist in train.npz: must never be touched.
            {"path": "val/Fight/heldout_secret.avi", "split": "test"},
        ]
    ).to_csv(split_csv, index=False)

    X_tr, _, y_tr, X_va, _, y_va, val_paths = load_rwf_train_val(npz_path, split_csv)

    assert len(X_tr) == 2 and len(y_tr) == 2
    assert len(X_va) == 2 and len(y_va) == 2
    assert val_paths == ["train/NonFight/c.avi", "train/Fight/d.avi"]
    assert "val/Fight/heldout_secret.avi" not in val_paths


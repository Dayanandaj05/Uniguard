"""Offline tests for `scripts/eval_pretrained_videomae.py` (synthetic folders, fake model)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.eval_pretrained_videomae import find_data_root, main, run_tag


def _make_root(base: Path, name: str) -> Path:
    root = base / name
    (root / "train" / "Fight").mkdir(parents=True)
    (root / "val").mkdir()
    return root


def test_find_data_root_single(tmp_path: Path) -> None:
    root = _make_root(tmp_path, "datasets/owner/rwf/RWF-2000")
    assert find_data_root(tmp_path) == root


def test_find_data_root_none(tmp_path: Path) -> None:
    (tmp_path / "x" / "train" / "Fight").mkdir(parents=True)  # no val/ sibling
    with pytest.raises(SystemExit, match="found 0"):
        find_data_root(tmp_path)


def test_find_data_root_several(tmp_path: Path) -> None:
    _make_root(tmp_path, "a")
    _make_root(tmp_path, "b")
    with pytest.raises(SystemExit, match="found 2"):
        find_data_root(tmp_path)


def test_run_tag_marks_limited_runs() -> None:
    assert run_tag("org/model", 0) == "org_model"
    assert run_tag("org/model", 8) == "org_model_limit8"


def test_main_exits_when_nothing_is_scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModel:
        config = SimpleNamespace(id2label={0: "Fight", 1: "NonFight"}, num_frames=16)

        def to(self, device: str) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

    fake = SimpleNamespace(
        __version__="fake",
        VideoMAEForVideoClassification=SimpleNamespace(from_pretrained=lambda _: FakeModel()),
        VideoMAEImageProcessor=SimpleNamespace(from_pretrained=lambda _: None),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    split_csv = tmp_path / "split.csv"
    split_csv.write_text("path,label,group,split\nmissing.avi,0,g,val\n")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "x", "--model_id", "org/model", "--data_root", str(tmp_path), "--split_csv", str(split_csv),
        "--out_dir", str(out), "--splits", "val", "--limit", "1",
    ])
    with pytest.raises(SystemExit, match="scored 0 clips"):
        main()
    assert (out / "decode_failures_val_org_model_limit1.csv").exists()

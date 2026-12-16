"""The generated Kaggle job is private, valid Python and never asks for test data."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.kaggle_train import build_job


def test_build_job(tmp_path: Path) -> None:
    kernel = build_job(tmp_path, "u", "My_Run", "u/prep", "abc123", ["--variants", "attn"], gpu=False)
    assert kernel == "u/uniguard-train-my-run"
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["kernel_sources"] == ["u/prep"] and not meta["enable_gpu"]
    code = (tmp_path / "run.py").read_text()
    compile(code, "run.py", "exec")
    assert "test.npz" not in code and "abc123" in code and "'--variants', 'attn'" in code

"""Unit tests for `src.common.paths` using `pytest` `tmp_path` only."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.common.paths import ReadOnlyDataRootError, assert_not_inside_data_root, load_paths


def _write_cfg(cfg_path: Path, payload: dict) -> Path:
    """Write a temporary YAML config file for testing."""
    with cfg_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle)
    return cfg_path


def test_load_paths_passes_when_data_root_missing(tmp_path: Path) -> None:
    """`load_paths` must succeed even when the external drive (`data_root`) is unmounted."""
    cfg_path = _write_cfg(
        tmp_path / "config.yaml",
        {
            "data_root": "data",
            "data_root_readonly": True,
            "cache_dir": "cache",
            "output_dir": "outputs",
        },
    )

    paths = load_paths(cfg_path, base_dir=tmp_path)

    assert paths.data_root == (tmp_path / "data").resolve()
    assert not paths.data_root.exists()
    assert paths.cache_dir == (tmp_path / "cache").resolve()
    assert paths.output_dir == (tmp_path / "outputs").resolve()
    assert paths.results_dir == (tmp_path / "outputs" / "results").resolve()

    # Lazily checking `require_data_root()` should fail clearly when unmounted.
    with pytest.raises(FileNotFoundError, match="Dataset root"):
        paths.require_data_root()


def test_require_data_root_and_ensure_writable_dirs(tmp_path: Path) -> None:
    """Writable dirs are created on local disk without touching `data_root`."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cfg_path = _write_cfg(
        tmp_path / "config.yaml",
        {
            "data_root": "data",
            "data_root_readonly": True,
            "cache_dir": "cache",
            "output_dir": "outputs",
        },
    )

    paths = load_paths(cfg_path, base_dir=tmp_path)
    assert paths.require_data_root() == data_dir.resolve()

    paths.ensure_writable_dirs()
    assert paths.cache_dir.is_dir()
    assert paths.alerts_dir.is_dir()
    assert paths.demos_dir.is_dir()
    assert paths.results_dir.is_dir()
    assert paths.weights_dir.is_dir()


@pytest.mark.parametrize(
    "bad_cache_dir",
    [
        "data",
        "data/cache",
        "data/nested/features",
        "outputs/../data/cache",
    ],
)
def test_load_paths_rejects_cache_inside_data_root(tmp_path: Path, bad_cache_dir: str) -> None:
    """Any `cache_dir` resolving inside `data_root` must fail immediately."""
    cfg_path = _write_cfg(
        tmp_path / "config.yaml",
        {
            "data_root": "data",
            "data_root_readonly": True,
            "cache_dir": bad_cache_dir,
            "output_dir": "outputs",
        },
    )

    with pytest.raises(ReadOnlyDataRootError, match="cache_dir"):
        load_paths(cfg_path, base_dir=tmp_path)


@pytest.mark.parametrize(
    "bad_output_dir",
    [
        "data",
        "data/outputs",
        "cache/../data/results",
    ],
)
def test_load_paths_rejects_output_inside_data_root(tmp_path: Path, bad_output_dir: str) -> None:
    """Any `output_dir` resolving inside `data_root` must fail immediately."""
    cfg_path = _write_cfg(
        tmp_path / "config.yaml",
        {
            "data_root": "data",
            "data_root_readonly": True,
            "cache_dir": "cache",
            "output_dir": bad_output_dir,
        },
    )

    with pytest.raises(ReadOnlyDataRootError, match="output_dir"):
        load_paths(cfg_path, base_dir=tmp_path)


def test_load_paths_rejects_explicit_sub_output_inside_data_root(tmp_path: Path) -> None:
    """Even if `output_dir` is safe, a sub-output path inside `data_root` must raise."""
    cfg_path = _write_cfg(
        tmp_path / "config.yaml",
        {
            "data_root": "data",
            "data_root_readonly": True,
            "cache_dir": "cache",
            "output_dir": "outputs",
            "results_dir": "data/results",
        },
    )

    with pytest.raises(ReadOnlyDataRootError, match="results_dir"):
        load_paths(cfg_path, base_dir=tmp_path)


def test_load_paths_catches_symlinked_data_root(tmp_path: Path) -> None:
    """Symlinked `data/` pointing to an external volume must still block writes there."""
    external_drive = tmp_path / "external_ntfs_drive"
    external_drive.mkdir()
    symlink_data = tmp_path / "data"
    symlink_data.symlink_to(external_drive)

    cfg_path = _write_cfg(
        tmp_path / "config.yaml",
        {
            "data_root": "data",
            "data_root_readonly": True,
            "cache_dir": str(external_drive / "cache"),
            "output_dir": "outputs",
        },
    )

    with pytest.raises(ReadOnlyDataRootError, match="cache_dir"):
        load_paths(cfg_path, base_dir=tmp_path)


def test_assert_not_inside_data_root_allows_sibling_path(tmp_path: Path) -> None:
    """Sibling directories on local disk are permitted."""
    data_root = tmp_path / "data"
    data_like_sibling = tmp_path / "data_cache"

    resolved = assert_not_inside_data_root(data_like_sibling, data_root, label="cache_dir")
    assert resolved == data_like_sibling.resolve()


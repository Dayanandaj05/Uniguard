"""Configuration loading and read-only dataset path enforcement for UniGuard.

Why this module exists:
On macOS, the external NTFS dataset drive (`data/`) is mounted read-only.
Any accidental write to `cache_dir` or `output_dir` inside `data_root` will fail
at runtime (or corrupt data on other setups). This module resolves all project
paths up front and enforces that no writable directory resolves inside
`data_root`, while allowing `data_root` itself to be absent when the drive is
unmounted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Resolve repository root from `src/common/paths.py` -> repo root is two levels up.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.yaml"


_FOLDERS = re.compile(r"""(?<![\w.~/-])/(?:[^/\s'",:;()\[\]]+/)+""")


def redact_paths(text: str) -> str:
    """Text safe to show or log: paths inside the repo become relative, other absolute paths lose their folders."""
    return _FOLDERS.sub("", text.replace(f"{PROJECT_ROOT}/", ""))


class ReadOnlyDataRootError(ValueError):
    """Raised when a writable path resolves inside the read-only data_root."""


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem paths for a UniGuard run.

    Attributes:
        project_root: Root directory of the UniGuard repository.
        data_root: Path to the external dataset directory (may not exist yet).
        data_root_readonly: Flag indicating `data_root` must never be written to.
        cache_dir: Local Mac directory for cached frames, motion energy, and features.
        output_dir: Local Mac directory for all generated artifacts.
        alerts_dir: Subdirectory under `output_dir` for alert JSON/clips.
        demos_dir: Subdirectory under `output_dir` for annotated demo videos.
        results_dir: Subdirectory under `output_dir` for evaluation metrics.
        weights_dir: Local Mac directory for downloaded model weights.
    """

    project_root: Path
    data_root: Path
    data_root_readonly: bool
    cache_dir: Path
    output_dir: Path
    alerts_dir: Path
    demos_dir: Path
    results_dir: Path
    weights_dir: Path

    def require_data_root(self) -> Path:
        """Verify that `data_root` exists and is readable, then return it.

        Called lazily by scripts that actually read dataset files so that unit
        tests and offline checks can import and run without the drive mounted.
        """
        if not self.data_root.exists() or not self.data_root.is_dir():
            raise FileNotFoundError(
                f"Dataset root '{self.data_root}' is missing or not a directory. "
                "Mount the external NTFS drive and verify the 'data/' symlink before running."
            )
        return self.data_root

    def ensure_writable_dirs(self) -> None:
        """Create local Mac writable directories (never touches `data_root`)."""
        for path in (
            self.cache_dir,
            self.output_dir,
            self.alerts_dir,
            self.demos_dir,
            self.results_dir,
            self.weights_dir,
        ):
            assert_not_inside_data_root(path, self.data_root, label=path.name)
            path.mkdir(parents=True, exist_ok=True)


def _resolve_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve `raw_path` relative to `base_dir` without requiring it to exist.

    Using `resolve(strict=False)` normalizes `..` segments and follows symlinks
    (including broken symlinks to an unmounted drive) so containment checks
    catch symlink aliases into `data_root`.
    """
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate.resolve(strict=False)


def assert_not_inside_data_root(
    candidate: Path,
    data_root: Path,
    label: str = "path",
) -> Path:
    """Raise `ReadOnlyDataRootError` if `candidate` resolves inside `data_root`."""
    resolved_candidate = candidate.resolve(strict=False)
    resolved_data_root = data_root.resolve(strict=False)

    if resolved_candidate.is_relative_to(resolved_data_root):
        raise ReadOnlyDataRootError(
            f"Writable {label} '{resolved_candidate}' resolves inside read-only "
            f"data_root '{resolved_data_root}'. All caches, weights, and outputs "
            "must stay on the Mac internal disk."
        )
    return resolved_candidate


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration into a dictionary."""
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config '{cfg_path}', got {type(data).__name__}")
    return data


def load_paths(
    config_path: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> ProjectPaths:
    """Load config and validate that all writable paths stay outside `data_root`.

    Args:
        config_path: Path to YAML config. Defaults to `configs/default.yaml`.
        base_dir: Base directory for resolving relative paths in the config.
            Defaults to `PROJECT_ROOT`; tests can pass `tmp_path`.
    """
    cfg = load_config(config_path)
    root = Path(base_dir).resolve(strict=False) if base_dir is not None else PROJECT_ROOT

    for required_key in ("data_root", "cache_dir", "output_dir"):
        if required_key not in cfg or not cfg[required_key]:
            raise KeyError(f"Missing required path key '{required_key}' in config")

    data_root = _resolve_path(cfg["data_root"], root)
    data_root_readonly = bool(cfg.get("data_root_readonly", True))

    cache_dir = assert_not_inside_data_root(
        _resolve_path(cfg["cache_dir"], root), data_root, label="cache_dir"
    )
    output_dir = assert_not_inside_data_root(
        _resolve_path(cfg["output_dir"], root), data_root, label="output_dir"
    )
    weights_dir = assert_not_inside_data_root(
        _resolve_path(cfg.get("weights_dir", "weights"), root),
        data_root,
        label="weights_dir",
    )

    alerts_dir = assert_not_inside_data_root(
        _resolve_path(cfg.get("alerts_dir", output_dir / "alerts"), root),
        data_root,
        label="alerts_dir",
    )
    demos_dir = assert_not_inside_data_root(
        _resolve_path(cfg.get("demos_dir", output_dir / "demos"), root),
        data_root,
        label="demos_dir",
    )
    results_dir = assert_not_inside_data_root(
        _resolve_path(cfg.get("results_dir", output_dir / "results"), root),
        data_root,
        label="results_dir",
    )

    return ProjectPaths(
        project_root=root,
        data_root=data_root,
        data_root_readonly=data_root_readonly,
        cache_dir=cache_dir,
        output_dir=output_dir,
        alerts_dir=alerts_dir,
        demos_dir=demos_dir,
        results_dir=results_dir,
        weights_dir=weights_dir,
    )


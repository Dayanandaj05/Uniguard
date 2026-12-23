"""Load configs/live.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "live.yaml"


def load_live_config(path: str | Path | None = None) -> dict[str, Any]:
    """The live settings as nested dicts."""
    return yaml.safe_load(Path(path or DEFAULT).read_text())

"""Quiet / Balanced / Sensitive: the camera's alert thresholds (values and their measured cost from
configs/presets_live.json, written by scripts/mission_presets.py). Balanced is the model config as loaded."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
PRESETS = CONFIGS / "presets_live.json"
VIDEO_PRESETS = CONFIGS / "presets_final.json"  # with the video fall model (scripts/fall_switch_results.py)


def file_for(thresholds: Mapping[str, float]) -> Path:
    """The table measured with the fall model in use."""
    return VIDEO_PRESETS if "fall_video" in thresholds else PRESETS


def table(path: Path = PRESETS) -> dict[str, Any]:
    """The presets, or nothing if they were never measured."""
    return json.loads(path.read_text())["presets"] if path.is_file() else {}


def apply(models: Any, decider: Any, name: str, path: Path | None = None) -> None:
    """Set the thresholds of `name` on the loaded models and the window decider. Critical is never changed."""
    base = getattr(models, "base_thresholds", None)
    if base is None:
        base = models.base_thresholds = dict(models.thresholds)
    path = file_for(base) if path is None else path
    values = dict(base) if name == "balanced" else dict(base, **table(path).get(name, {}).get("thresholds", {}))
    models.thresholds.update(values)
    if getattr(models, "suspicious", None) is not None:
        models.suspicious.threshold = values["suspicious"]
    if getattr(models, "fall_model", None) is not None:
        models.fall_model["threshold"] = values["fall"]
    cfg = getattr(models, "alert_cfg", None)
    if cfg is not None:
        changed = {"t1_potential": values["violence_potential"],
                   "release_threshold": values["violence_potential"] * 2 / 3}
        models.alert_cfg = replace(cfg, **changed)
        for machine in (decider.scene, decider.distress):
            machine.cfg = replace(machine.cfg, **changed)

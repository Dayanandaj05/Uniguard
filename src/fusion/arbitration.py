"""Cross-category arbitration: drop alerts that a confirmed fall or a lone person makes implausible.

Two optional rules, both only ever REMOVE alerts, and neither can touch a Critical alert or a fall alert:

* fall precedence: a Potential Violence or Suspicious-activity alert that involves a person who raised a Critical
  fall alert within `window_s` seconds is dropped, unless its violence score reaches the Critical threshold
  (after a fall, people gather round the fallen person, and the scene model reads that as violence);
* two-person gate: a Potential Violence alert is dropped when fewer than two people were tracked in its window
  (a fight needs two). Missed detections in crowded or low-resolution footage make this rule risky, so it is only
  adopted if the validation replay shows no loss of recall.

Off by default (configs/arbitration.json). Evidence for adopting it: docs/IMPROVE_PLAN.md, experiment E6.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CONFIG = Path("configs/arbitration.json")


@dataclass(frozen=True)
class ArbitrationConfig:
    """Which rules are on, and the time span of the fall-precedence rule."""

    fall_precedence: bool = False
    two_person_gate: bool = False
    window_s: float = 5.0


def load_config(path: Path = CONFIG) -> ArbitrationConfig | None:
    """The configured rules, or None when arbitration is switched off (or the file is missing)."""
    if not path.is_file():
        return None
    raw = json.loads(path.read_text())
    if not raw.get("enabled", False):
        return None
    return ArbitrationConfig(bool(raw.get("fall_precedence", False)), bool(raw.get("two_person_gate", False)),
                             float(raw.get("window_s", 5.0)))


def alert_seconds(alert: Mapping[str, Any]) -> float:
    """Time of an alert, from its 'video+7.50s' timestamp."""
    return float(str(alert["timestamp"]).split("+")[1].rstrip("s"))


def _ids(alert: Mapping[str, Any]) -> set[str]:
    return {t for t in str(alert.get("track_id") or "").split(",") if t and t != "None"}


def people_in_window(tracked: Mapping[str, Any], start: int, end: int) -> int:
    """Tracks with a box in at least a third of the window's frames."""
    need = max(1, (end - start) // 3)
    return sum(sum(b is not None for b in boxes[start:end]) >= need for boxes in tracked["boxes"])


def arbitrate(alerts: Sequence[dict[str, Any]], windows: Sequence[Mapping[str, Any]], tracked: Mapping[str, Any],
              cfg: ArbitrationConfig, violence_critical: float) -> list[dict[str, Any]]:
    """The alerts that survive the enabled rules, in their original order."""
    fps = float(tracked["fps"])
    falls = [(alert_seconds(a), _ids(a)) for a in alerts
             if a.get("module") == "Distress" and a.get("category") == "fall" and a.get("level") == "Critical"]
    kept = []
    for a in alerts:
        module, t = a.get("module"), alert_seconds(a)
        if a.get("level") == "Potential" and module in ("Violence", "Suspicious activity"):
            strong = module == "Violence" and a.get("expert_scores", {}).get("violence", 0.0) >= violence_critical
            if cfg.fall_precedence and not strong and any(
                    abs(t - ft) <= cfg.window_s and _ids(a) & fids for ft, fids in falls):
                continue
            if cfg.two_person_gate and module == "Violence" and not strong:
                w = min(windows, key=lambda w: abs(w["end_frame"] / fps - t))
                if people_in_window(tracked, w["start_frame"], w["end_frame"]) < 2:
                    continue
        kept.append(a)
    return kept

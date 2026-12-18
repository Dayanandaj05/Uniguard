"""A second opinion on violence alerts: the fine-tuned VideoMAE confirms or vetoes a CATA alert.

CATA (paper 1) still decides: a window can only alert when CATA is at or above the Potential threshold t1.
For those windows only, VideoMAE scores the same 16 frames; if it is below `t_confirm` the window's violence score
is lowered to `downgrade * t1`, so the alert logic sees no violence there. Windows CATA does not flag are never
sent to VideoMAE, so the cost is paid only when an alert is about to be raised.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

CONFIG = Path("configs/violence_confirm.json")


def gate(cata_score: float, confirm_p: float | None, t1: float, t_confirm: float, downgrade: float = 0.5) -> float:
    """The violence score the alert logic should see."""
    if cata_score < t1 or confirm_p is None or confirm_p >= t_confirm:
        return cata_score
    return min(cata_score, t1 * downgrade)


def with_confirmation(violence: Callable, confirm: Callable[[list[np.ndarray]], float], t1: float, t_confirm: float,
                      downgrade: float = 0.5) -> Callable:
    """Wrap a CATA window scorer (see scripts/run_pipeline.load_violence). Keeps its heat, bounds and frames."""
    seen: dict[int, float] = {}

    def scored(i: int) -> tuple[float, np.ndarray | None]:
        s, attn = violence(i)
        if s < t1:
            return s, attn
        if i not in seen:
            seen[i] = confirm(list(violence.frames(i)))
        return gate(s, seen[i], t1, t_confirm, downgrade), attn

    for name in ("heat", "bounds", "frames"):
        if hasattr(violence, name):
            setattr(scored, name, getattr(violence, name))
    scored.name = f"{getattr(violence, 'name', 'violence')} + VideoMAE confirmation"
    scored.confirmations = seen
    return scored


def load_config(path: Path = CONFIG) -> dict[str, Any] | None:
    """The confirmation settings, or None when the file is absent or switched off."""
    if not path.is_file():
        return None
    cfg = json.loads(path.read_text())
    return cfg if cfg.get("enabled") else None

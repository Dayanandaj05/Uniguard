"""Optional high-accuracy violence score: mean of the CATA and fine-tuned VideoMAE logits.

CATA (paper 1) still supplies the attention and the Grad-CAM heatmap; the alert score is the ensemble. The threshold
must come from normal footage of the site (scripts/calibrate_site.py): thresholds from another domain do not transfer
(outputs/results/violence_ensemble.json). VideoMAE runs on every window, so this mode is slower.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

CONFIG = Path("configs/violence_ensemble.json")


def logit(p: float | np.ndarray) -> float | np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ensemble(cata: float | np.ndarray, videomae: float | np.ndarray) -> float | np.ndarray:
    """Probability whose logit is the mean of the two logits."""
    return 1 / (1 + np.exp(-(logit(cata) + logit(videomae)) / 2))


def with_ensemble(violence: Callable, scorer: Callable[[list[np.ndarray]], float], partner: str = "VideoMAE") -> Callable:
    """Wrap a CATA window scorer so each window returns the ensemble score (attention is CATA's). Keeps heat, bounds, frames."""
    seen: dict[int, float] = {}

    def scored(i: int) -> tuple[float, np.ndarray | None]:
        s, attn = violence(i)
        if i not in seen:
            seen[i] = float(scorer(list(violence.frames(i))))
        return float(ensemble(s, seen[i])), attn

    for name in ("heat", "bounds", "frames"):
        if hasattr(violence, name):
            setattr(scored, name, getattr(violence, name))
    scored.name = f"{getattr(violence, 'name', 'violence')} + {partner} ensemble"
    scored.videomae = seen
    return scored


def load_config(path: Path = CONFIG) -> dict[str, Any] | None:
    """The ensemble settings, or None when the file is absent or switched off."""
    if not path.is_file():
        return None
    cfg = json.loads(path.read_text())
    return cfg if cfg.get("enabled") else None

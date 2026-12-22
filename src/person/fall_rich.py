"""Fall features with more of the time course, and a scorer the pipeline can load.

`rich_features` = the 9 live features plus summaries of four per-frame signals (torso angle, hip height, body
aspect, hip speed): quantiles, the size and timing of the largest change, and the level before and after it.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.person.fall_classifier import track_features
from src.person.fall_sequence import STEPS, sequence

N_RICH = 9 + 4 * 10


def rich_features(track: np.ndarray, fps: float, cfg: Mapping[str, Any]) -> np.ndarray | None:
    """49 numbers for one track (T, 17, 3), or None if the track is too poorly seen."""
    base = track_features(track, fps, cfg)
    if base is None:
        return None
    seq = sequence([np.asarray(track)], fps, cfg)
    if seq is None:
        return np.concatenate([base, np.full(N_RICH - 9, np.nan)])
    quarter = STEPS // 4
    out = [base]
    for c in seq.astype(np.float64):
        step = c[quarter // 2:] - c[:-(quarter // 2)]
        at = int(np.argmax(np.abs(step)))
        out.append(np.array([
            *np.percentile(c, [10, 50, 90]), c[:quarter].mean(), c[-quarter:].mean(), c[-quarter:].mean() - c[:quarter].mean(),
            c[-quarter:].std(), step[at], at / len(step), np.abs(np.diff(c)).mean()]))
    return np.concatenate(out)


class RichModel:
    """A fitted classifier on `rich_features`, scored through `window_score` like the other live fall scorers."""

    def __init__(self, clf: Any) -> None:
        self.clf = clf

    def window_score(self, track: np.ndarray, fps: float, cfg: Mapping[str, Any]) -> float | None:
        f = rich_features(track, fps, cfg)
        return None if f is None else float(self.clf.predict_proba(np.nan_to_num(f)[None])[0, 1])

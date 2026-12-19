"""Fall scorer that averages the 9-feature random forest with a small 1D-CNN on the pose sequence.

Used by `analyse` through `window_score`; the saved dict is {"model": FallEnsemble, "threshold": float}.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.person.fall_classifier import track_features

STEPS = 48


def sequence(tracks: Sequence[np.ndarray] | np.ndarray, fps: float, cfg: Mapping[str, Any]) -> np.ndarray | None:
    """[4, STEPS]: torso angle, hip height, log bounding aspect, hip speed (torso lengths) of the best-seen track."""
    best, score = None, 0
    for t in tracks:
        t = np.asarray(t, dtype=np.float64)
        vis = t[..., 2] >= cfg["conf_min"]
        n = int((vis[:, [5, 6]].any(1) & vis[:, [11, 12]].any(1)).sum())
        if n > score:
            best, score = (t, vis), n
    if best is None or score < 10:
        return None
    t, vis = best

    def mid(a: int, b: int) -> np.ndarray:
        n = vis[:, [a, b]].sum(1)
        pts = np.where(vis[:, [a, b], None], t[:, [a, b], :2], 0.0).sum(1)
        return np.where(n[:, None] > 0, pts / np.maximum(n, 1)[:, None], np.nan)

    sh, hip = mid(5, 6), mid(11, 12)
    vec = sh - hip
    ok = np.isfinite(vec).all(1)
    torso = float(np.percentile(np.linalg.norm(vec[ok], axis=1), 75)) or 1.0
    angle = np.degrees(np.arctan2(np.abs(vec[:, 0]), -vec[:, 1])) / 90.0
    hy = hip[:, 1] / torso
    asp = np.array([np.log((np.ptp(t[f, vis[f], 0]) + 1) / (np.ptp(t[f, vis[f], 1]) + 1)) if vis[f].sum() > 1 else np.nan
                    for f in range(len(t))])
    idx = np.where(ok)[0]
    speed = np.gradient(np.interp(np.arange(len(t)), idx, hy[idx])) * fps
    chans = []
    for c in (angle, hy - np.nanmedian(hy[ok]), asp, np.clip(speed, -5, 5)):
        c = np.interp(np.arange(len(t)), idx, np.nan_to_num(c[idx]))[idx[0]:idx[-1] + 1]
        chans.append(np.interp(np.linspace(0, len(c) - 1, STEPS), np.arange(len(c)), c))
    return np.stack(chans).astype(np.float32)


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.f = torch.nn.Sequential(
            torch.nn.Conv1d(4, 16, 5, padding=2), torch.nn.ReLU(), torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(16, 32, 5, padding=2), torch.nn.ReLU(), torch.nn.AdaptiveMaxPool1d(1),
            torch.nn.Flatten(), torch.nn.Dropout(0.3), torch.nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x).squeeze(-1)


class FallEnsemble:
    """Average of forest probability and mean CNN probability for one track window."""

    def __init__(self, forest: Any, cnn_states: Sequence[dict]) -> None:
        self.forest, self.cnn_states = forest, [dict(s) for s in cnn_states]
        self._nets: list[Net] | None = None

    def nets(self) -> list[Net]:
        if self._nets is None:
            self._nets = []
            for s in self.cnn_states:
                n = Net()
                n.load_state_dict(s)
                self._nets.append(n.eval())
        return self._nets

    def window_score(self, track: np.ndarray, fps: float, cfg: Mapping[str, Any]) -> float | None:
        feats, seq = track_features(track, fps, cfg), sequence([track], fps, cfg)
        if feats is None or seq is None:
            return None
        rf = float(self.forest.predict_proba(feats[None])[0, 1])
        with torch.no_grad():
            cnn = float(np.mean([torch.sigmoid(n(torch.from_numpy(seq)[None])).item() for n in self.nets()]))
        return (rf + cnn) / 2

    def __getstate__(self) -> dict:
        return {"forest": self.forest, "cnn_states": self.cnn_states, "_nets": None}

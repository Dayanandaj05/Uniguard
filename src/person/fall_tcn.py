"""Fall model over time: a small 1-D convolutional network on one person's keypoints for one 5 s window.

The forest it is compared with sees nine summaries of a window; this network sees the movement itself, so it can
tell "dropped and stayed down" from "sat down slowly". Keypoints are put in a body-sized, position-free frame:
origin at where the hips first were, unit = torso length. So the input does not depend on where the camera is or how
large the person looks. Missing joints are zero with confidence zero.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

HZ, STEPS = 10.0, 50  # 5 s at 10 steps a second, whatever the camera's frame rate
MIN_STEPS = 10  # fewer steps with a shoulder and a hip in view: no judgement
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # COCO-17 left <-> right
CHANNELS = 17 * 3 + 4


def steps(track: np.ndarray, fps: float) -> np.ndarray:
    """A window of keypoints (T, 17, 3) resampled to STEPS rows at HZ; a short window is padded with "unseen"."""
    t = np.asarray(track, dtype=np.float32)
    at = np.floor(np.arange(STEPS) / HZ * fps + 0.5).astype(int)
    out = np.zeros((STEPS, 17, 3), dtype=np.float32)
    inside = at < len(t)
    out[inside] = t[at[inside]]
    return out


def channels(k: np.ndarray, conf: float) -> np.ndarray | None:
    """(CHANNELS, STEPS) network input from resampled keypoints, or None if the body is hardly seen."""
    seen = k[..., 2] >= conf
    both = (seen[:, 5] | seen[:, 6]) & (seen[:, 11] | seen[:, 12])
    if both.sum() < MIN_STEPS:
        return None

    def mid(a: int, b: int) -> np.ndarray:
        w = seen[both][:, [a, b], None]
        return (k[both][:, [a, b], :2] * w).sum(1) / w.sum(1)

    shoulders, hips = mid(5, 6), mid(11, 12)
    spine = shoulders - hips
    torso = float(np.percentile(np.linalg.norm(spine, axis=1), 75)) or 1.0
    origin = np.median(hips[:int(HZ)], axis=0)
    xy = np.where(seen[..., None], (k[..., :2] - origin) / torso, 0.0)
    out = np.zeros((STEPS, CHANNELS), dtype=np.float32)
    out[:, :34] = np.clip(xy, -8, 8).reshape(STEPS, 34)
    out[:, 34:51] = np.where(seen, k[..., 2], 0.0)
    norm = np.linalg.norm(spine, axis=1) / torso
    safe = np.maximum(np.linalg.norm(spine, axis=1), 1e-6)
    index = np.flatnonzero(both)
    out[index, 51] = -spine[:, 1] / safe  # 1 upright, 0 lying, -1 head down
    out[index, 52] = norm
    height = (hips[:, 1] - origin[1]) / torso
    out[index, 53] = np.clip(height, -8, 8)
    speed = np.zeros(len(index), dtype=np.float32)
    if len(index) > 1:
        speed[1:] = np.diff(height) / (np.diff(index) / HZ)
    out[index, 54] = np.clip(speed, -8, 8) / 2
    return out.T


def augment(k: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A changed copy of resampled keypoints (STEPS, 17, 3): other side, build, camera tilt, timing, missed joints.
    SYNTHETIC: used to train, never to measure."""
    out = k.copy()
    seen = out[..., 2] > 0
    centre = out[..., :2][seen].mean(0) if seen.any() else np.zeros(2)
    xy = out[..., :2] - centre
    if rng.random() < 0.5:
        xy[..., 0] *= -1
        xy, out = xy[:, MIRROR], out[:, MIRROR]
    angle = np.radians(rng.uniform(-12, 12))
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xy = xy @ turn.T * np.array([rng.uniform(0.7, 1.3), rng.uniform(0.85, 1.15)])
    xy += rng.normal(0, 0.015, xy.shape) * (np.abs(xy).max() or 1.0)
    out[..., :2] = xy + centre
    out[rng.random((STEPS, 17)) < 0.05] = 0.0
    if rng.random() < 0.3:  # one limb hidden for a while
        start = int(rng.integers(0, STEPS - 10))
        out[start:start + 10, rng.choice(17, 4, replace=False)] = 0.0
    out[out[..., 2] <= 0] = 0.0
    source = np.clip(np.round(np.arange(STEPS) * rng.uniform(0.8, 1.2) + rng.uniform(-8, 8)), 0, STEPS - 1)
    return out[source.astype(int)]


class Net(torch.nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        layers, inputs = [], CHANNELS
        for dilation in (1, 2, 4):
            layers += [torch.nn.Conv1d(inputs, width, 5, padding=2 * dilation, dilation=dilation),
                       torch.nn.BatchNorm1d(width), torch.nn.ReLU(), torch.nn.Dropout(0.2)]
            inputs = width
        self.body = torch.nn.Sequential(*layers)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(2 * width, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        return self.head(torch.cat([h.amax(-1), h.mean(-1)], 1)).squeeze(-1)


class TcnModel:
    """An ensemble of nets, scored through `window_score` like the other live fall scorers."""

    def __init__(self, states: list[dict[str, Any]]) -> None:
        self.states = states
        self._nets: list[Net] | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {"states": self.states, "_nets": None}

    def nets(self) -> list[Net]:
        if self._nets is None:
            self._nets = []
            for state in self.states:
                net = Net()
                net.load_state_dict(state)
                self._nets.append(net.eval())
        return self._nets

    @torch.no_grad()
    def probabilities(self, x: np.ndarray) -> np.ndarray:
        """Fall probability of each prepared window in x (N, CHANNELS, STEPS)."""
        t = torch.from_numpy(x)
        return np.mean([torch.sigmoid(net(t)).numpy() for net in self.nets()], axis=0)

    def window_score(self, track: np.ndarray, fps: float, cfg: Mapping[str, Any]) -> float | None:
        x = channels(steps(track, fps), cfg["conf_min"])
        return None if x is None else float(self.probabilities(x[None])[0])


def save(path: str | Path, model: TcnModel, threshold: float) -> None:
    import joblib

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, path)

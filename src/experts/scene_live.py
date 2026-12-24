"""Suspicious activity from the whole picture, one 5 s window at a time (optional; off by default).

The UCF scene model (CLIP + VideoMAE features, multiple-instance head) scores a window as if it were one of the
32 segments it was trained on. It sees the scene, not a person, so an alert from it names nobody and has no
per-person heatmap. Measured in docs/build/EXPERIMENTS.md S2: it catches more than the per-person model, and raised
one false incident more on normal footage, which is why the per-person model stays the default.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from src.features.windows import sample_indices

WHOLE_VIEW = "scene"  # the "person" key of a score that belongs to nobody


class LiveScene:
    """Same interface as the live per-person module: `window(tracked, frames)`."""

    def __init__(self, head: str | Path, device: str) -> None:
        from src.experts.scene_ucf import SceneModel

        self.model = SceneModel(device, Path(head))
        self.threshold = 1.0  # set from the pinned model file

    @torch.no_grad()
    def score(self, frames: Sequence[np.ndarray]) -> float:
        """Probability for one window of BGR frames."""
        from src.experts.scene_ucf import unit

        seg = np.stack([cv2.cvtColor(cv2.resize(frames[i], (224, 224)), cv2.COLOR_BGR2RGB)
                        for i in sample_indices(len(frames))])[None]
        vmae, clip = self.model.features(seg)
        # the instance score of this one segment; the video-level pooling needs several segments
        x = np.concatenate([unit(vmae.astype(np.float32)), unit(clip.astype(np.float32))], -1)
        logit = float(np.mean([m.out(m.body(torch.from_numpy(x)))[0, 0].item() for m in self.model.heads]))
        return float(1 / (1 + np.exp(-logit)))

    def window(self, tracked: Mapping[str, Any], frames: Sequence[np.ndarray]) -> dict[str, dict[str, Any]]:
        if not frames:
            return {}
        return {WHOLE_VIEW: {"class": "Suspicious", "p": self.score(frames), "whole_view": True}}


class FileScene(LiveScene):
    """For file analysis: called with a window's [start, end) frames, like the per-person module."""

    def __init__(self, video: str | Path, head: str | Path, device: str) -> None:
        super().__init__(head, device)
        self.video = video

    def __call__(self, start: int, end: int) -> dict[str, dict[str, Any]]:
        from src.features.runtime import read_frames

        picks = [start + int(i) for i in sample_indices(end - start)]
        got = read_frames(self.video, picks)
        if not got:
            return {}
        return self.window({}, [got[min(got, key=lambda j: abs(j - p))] for p in picks])

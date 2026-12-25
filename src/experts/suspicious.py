"""Suspicious-activity module (paper 3): each tracked person gets their own CNN-LSTM score and heatmap.

The model learnt from video-level UCF-Crime labels, so a person's score is weak evidence; alerts from
it are "Potential" and go to a human to check.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import torch
import torchvision

from src.features.runtime import read_frames
from src.experts.person_clips import CROPS, STEP_SECONDS, crops
from src.models.cata import MEAN, STD
from src.models.person_crime import PersonCrime


SHOWN_AS_VIOLENCE = ("Assault", "Fighting", "Robbery")


class SuspiciousExpert:
    """Callable for `analyse`: window bounds -> {track id: (class, P(not normal), heat clip)}."""

    def __init__(self, video: str | Path, tracked: Mapping[str, Any], weights: str | Path = "weights/person_crime.pt",
                 backbone: torch.nn.Module | None = None, device: str = "cpu") -> None:
        if not Path(weights).is_file():
            raise FileNotFoundError(f"person-crime weights not found: {weights}")
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        self.classes, self.threshold = list(saved["classes"]), float(saved["threshold"])
        self.model = PersonCrime(len(self.classes))
        self.model.load_state_dict(saved["state"])
        self.device = device
        self.model.eval().to(device)
        self.backbone = (backbone or torchvision.models.mobilenet_v2(
            weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1).features).eval().to(device)
        self.video, self.tracked = video, tracked

    def _frames(self, picks: list[int]) -> list[np.ndarray]:
        got = read_frames(self.video, picks)
        return [got[min(got, key=lambda j: abs(j - p))] for p in picks]

    def __call__(self, start: int, end: int) -> dict[str, dict[str, Any]]:
        step = max(1, round(self.tracked["fps"] * STEP_SECONDS))
        # the middle 3 s of the window, at the spacing used in training
        span = step * (CROPS - 1) + 1
        first = start + max(0, (end - start - span) // 2)
        picks = [min(end - 1, first + k * step) for k in range(CROPS)]
        frames, out = None, {}
        for tid, boxes in zip(self.tracked["track_ids"], self.tracked["boxes"]):
            chosen = [boxes[i] for i in picks]
            if sum(b is not None for b in chosen) < CROPS // 2:
                continue
            frames = frames or self._frames(picks)
            clip = crops(frames, chosen)
            cls, p, cams = self._explain(clip)
            out[tid] = {"class": cls, "p": p, "picks": picks, "boxes": chosen, "cams": cams}
        return out

    def _explain(self, clip: np.ndarray) -> tuple[str, float, np.ndarray]:
        """(most likely crime class, P(not normal), Grad-CAM [16, h, w] for that class)."""
        x = torch.from_numpy((clip.astype(np.float32) / 255.0 - MEAN) / STD).permute(0, 3, 1, 2).to(self.device)
        with torch.no_grad():
            fmap = self.backbone(x.float())
        fmap.requires_grad_(True)
        probs = torch.softmax(self.model(fmap.mean((2, 3))[None]), -1)[0]
        best = 1 + int(probs[1:].argmax())
        grad = torch.autograd.grad(probs[best], fmap)[0]
        cam = torch.relu((grad.mean((2, 3), keepdim=True) * fmap).sum(1)).detach().cpu().numpy()
        name = self.classes[best]
        if name in SHOWN_AS_VIOLENCE:  # the violence model names these (98%, 98%, 77% of UCF training videos)
            name = "Unusual behaviour"
        return name, float(1 - probs[0].detach()), cam / cam.max() if cam.max() > 0 else cam

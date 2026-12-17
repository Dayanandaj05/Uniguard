"""Our fine-tuned VideoMAE (scripts/finetune_videomae.py), with the same preprocessing it was trained with."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

from scripts.finetune_videomae import BASE, MEAN, STD

WEIGHTS = Path("weights/videomae_finetuned.pt")


def prepare(frames: list[np.ndarray]) -> torch.Tensor:
    """16 RGB frames -> [1, 16, 3, 224, 224]."""
    clip = np.stack([cv2.resize(f, (224, 224)) for f in frames]).astype(np.float32) / 255.0
    return torch.from_numpy(((clip - MEAN) / STD).transpose(0, 3, 1, 2).copy())[None]


def finetuned_scorer(device: str, weights: Path = WEIGHTS) -> Callable[[list[np.ndarray]], float]:
    """(frames of one window, RGB) -> P(fight)."""
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification

    config = VideoMAEConfig.from_pretrained(BASE)
    config.id2label, config.label2id = {0: "NonFight", 1: "Fight"}, {"NonFight": 0, "Fight": 1}
    model = VideoMAEForVideoClassification(config)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model = model.float().to(device).eval()

    @torch.no_grad()
    def score(frames: list[np.ndarray]) -> float:
        return float(model(pixel_values=prepare(frames).to(device)).logits.softmax(-1)[0, 1])

    return score

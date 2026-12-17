"""Grad-CAM shape and range with tiny random models (no weights needed)."""

from __future__ import annotations

import numpy as np
import torch

from scripts.train_violence_kaggle import Head
from src.xai.gradcam import gradcam, overlay


def test_gradcam_returns_normalised_maps() -> None:
    torch.manual_seed(0)
    backbone = torch.nn.Conv2d(3, 1280, 8, stride=8).eval()
    rgb = np.random.default_rng(0).integers(0, 255, (16, 32, 32, 3), np.uint8)
    cams = gradcam(backbone, [(Head("attn").eval(), 0.0, 1.0)], rgb, np.zeros(16, np.float32))
    assert cams.shape == (16, 4, 4) and cams.min() >= 0 and cams.max() <= 1
    assert overlay(rgb[0], cams[0]).shape == (32, 32, 3)

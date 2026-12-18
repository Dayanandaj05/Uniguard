"""Grad-CAM for the own violence head: which image regions pushed the violence logit up.

Gradients run logit -> attention BiLSTM -> pooled features -> last MobileNetV2 conv map. It explains
only our BiLSTM score, not VideoMAE or the pose rules, and is not proof of causation.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch

from scripts.preprocess_rwf import MEAN, STD


def gradcam(backbone: torch.nn.Module, heads: Sequence[tuple], rgb: np.ndarray,
            motion: np.ndarray) -> np.ndarray:
    """Heatmaps [T, h, w] in 0..1, scaled together so frames can be compared.

    Args:
        backbone: MobileNetV2 feature extractor in eval mode.
        heads: (head, motion_mean, motion_sd) tuples, heads in eval mode.
        rgb: one window [T, H, W, 3] uint8.
        motion: motion energy [T].
    """
    dev = next(backbone.parameters()).device
    x = torch.from_numpy((rgb.astype(np.float32) / 255.0 - MEAN) / STD).permute(0, 3, 1, 2).to(dev)
    with torch.no_grad():
        fmap = backbone(x.float())
    fmap.requires_grad_(True)
    pooled = torch.nn.functional.adaptive_avg_pool2d(fmap, 1).flatten(1)[None]
    logits = [head(pooled, torch.from_numpy((motion - mu) / sd).float()[None].to(dev))[0] for head, mu, sd in heads]
    grad = torch.autograd.grad(torch.stack(logits).mean(), fmap)[0]
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * fmap).sum(1)).detach().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(frame_rgb: np.ndarray, cam: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """BGR image with the heatmap blended over the frame."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    heat = cv2.resize(cam.astype(np.float32), (bgr.shape[1], bgr.shape[0]))
    colour = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = strength * heat[..., None]
    return (bgr * (1 - alpha) + colour * alpha).astype(np.uint8)

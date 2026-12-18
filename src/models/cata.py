"""Paper 1 model: fine-tunable MobileNetV2 frame features into a BiLSTM with temporal attention."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchvision

from src.models.violence_head import ViolenceHead

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Model(torch.nn.Module):
    """Per-frame MobileNetV2 features into the BiLSTM head."""

    def __init__(self, finetune: bool, variant: str, pretrained: bool = True) -> None:
        super().__init__()
        weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.mobilenet_v2(weights=weights).features
        self.backbone.requires_grad_(False)
        self.first_trained = 14 if finetune else len(self.backbone)  # last five blocks
        self.backbone[self.first_trained:].requires_grad_(True)
        self.head = ViolenceHead(variant)

    def train(self, mode: bool = True) -> "Model":
        super().train(mode)
        self.backbone.eval()  # keep ImageNet batch-norm statistics
        return self

    def forward(self, x: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))
        f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1).view(b, t, -1)
        return self.head(f, motion)[0]


def load_cata(weights: str | Path, device: str = "cpu") -> Model:
    """The trained CATA model in eval mode, on `device` (the CPU unless asked otherwise)."""
    if not Path(weights).is_file():
        raise FileNotFoundError(f"CATA weights not found: {weights}")
    model = Model(finetune=True, variant="cata", pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.no_grad()
def score(model: Model, rgb: np.ndarray, motion: np.ndarray) -> tuple[float, np.ndarray]:
    """(violence probability, attention [16]) for one window of RGB uint8 frames."""
    dev = next(model.parameters()).device
    x = torch.from_numpy((rgb.astype(np.float32) / 255.0 - MEAN) / STD).permute(0, 3, 1, 2).to(dev)
    f = torch.nn.functional.adaptive_avg_pool2d(model.backbone(x.float()), 1).flatten(1)[None]
    logit, attention = model.head(f, torch.from_numpy(motion).float()[None].to(dev))
    return float(torch.sigmoid(logit)), attention[0].cpu().numpy()

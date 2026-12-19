"""CLIP-CATA violence scorer: frozen CLIP ViT-B/16 frame features under our CATA head (experiment E9).

Paper 1's CATA fine-tunes MobileNetV2; this keeps the same temporal head (BiLSTM, attention with a motion-energy
context) but reads frozen CLIP image embeddings, which scored higher on our validation split (E5). It is a stated
deviation from paper 1. Three heads (seeds 0 to 2) are averaged. A ViT has no convolutional feature map, so there is
no spatial Grad-CAM; the per-frame attention is returned for the explanation.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

CLIP_ID = "openai/clip-vit-base-patch16"
CLIP_MEAN = np.array([0.4815, 0.4578, 0.4082], dtype=np.float32)
CLIP_STD = np.array([0.2686, 0.2613, 0.2758], dtype=np.float32)


class FeatureHead(nn.Module):
    """BiLSTM with additive attention; `cata` adds a motion-energy context to the attention.

    Same layers and names as `Head` in scripts/train_violence_kaggle.py, so trained weights load into it
    (tests/test_clip_cata.py keeps the two in step).
    """

    def __init__(self, variant: str, d_in: int, h: int = 128, drop: float = 0.4) -> None:
        super().__init__()
        self.variant, self.drop = variant, nn.Dropout(drop)
        self.lstm = nn.LSTM(d_in, h, batch_first=True, bidirectional=True)
        self.W, self.v = nn.Linear(2 * h, 64), nn.Linear(64, 1, bias=False)
        if variant == "cata":
            self.emb = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
            self.U = nn.Linear(32, 64, bias=False)
        self.out = nn.Linear(2 * h, 1)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        o, _ = self.lstm(self.drop(x))
        if self.variant == "mean":
            return self.out(self.drop(o.mean(1))).squeeze(-1), None
        e = self.W(o)
        if self.variant == "cata":
            e = e + self.U(self.emb(m.unsqueeze(-1)))
        a = torch.softmax(self.v(torch.tanh(e)).squeeze(-1), dim=1)
        return self.out(self.drop((a.unsqueeze(-1) * o).sum(1))).squeeze(-1), a


def load_clip_vision(device: str) -> Any:
    """The frozen CLIP model, from the repo's own Hugging Face cache when it is there (no network needed)."""
    os.environ.setdefault("HF_HOME", str(Path("cache/hf").resolve()))
    from transformers import CLIPModel

    try:
        model = CLIPModel.from_pretrained(CLIP_ID, local_files_only=True)
    except OSError:
        model = CLIPModel.from_pretrained(CLIP_ID)
    return model.eval().to(device)


@torch.no_grad()
def clip_embed(model: Any, rgb: np.ndarray, device: str) -> np.ndarray:
    """CLIP image embeddings [T, 512] for uint8 RGB frames [T, 224, 224, 3]."""
    x = torch.from_numpy((rgb.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD).permute(0, 3, 1, 2).to(device)
    out = model.get_image_features(pixel_values=x)
    out = out if torch.is_tensor(out) else out.pooler_output  # transformers 5 wraps the tensor
    return out.float().cpu().numpy()


class ClipCata:
    """Callable like `src.models.cata.score`: (uint8 RGB [16, 224, 224, 3], motion [16]) -> (probability, attention)."""

    name = "CLIP-CATA"

    def __init__(self, weights: str | Path = "weights/cata_clip.pt", device: str = "cpu") -> None:
        if not Path(weights).is_file():
            raise FileNotFoundError(f"CLIP-CATA weights not found: {weights}")
        saved = torch.load(weights, map_location="cpu", weights_only=False)
        self.device = device
        self.mu, self.sd = saved["mu"], saved["sd"]
        self.motion_mu, self.motion_sd = float(saved["motion_mu"]), float(saved["motion_sd"])
        self.heads = []
        for state in saved["states"]:
            head = FeatureHead(saved["variant"], d_in=self.mu.shape[-1])
            head.load_state_dict(state)
            self.heads.append(head.eval().to(device))
        self.clip = load_clip_vision(device)

    def __call__(self, rgb: np.ndarray, motion: np.ndarray) -> tuple[float, np.ndarray]:
        feats = (clip_embed(self.clip, rgb, self.device)[None] - self.mu) / self.sd
        x = torch.from_numpy(feats.astype(np.float32)).to(self.device)
        m = torch.from_numpy(((motion - self.motion_mu) / self.motion_sd).astype(np.float32))[None].to(self.device)
        with torch.no_grad():
            outs = [head(x, m) for head in self.heads]
        prob = float(np.mean([torch.sigmoid(o[0]).item() for o in outs]))
        attn = np.mean([o[1][0].cpu().numpy() for o in outs], axis=0)
        return prob, attn

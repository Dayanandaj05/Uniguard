"""Fine-tuned ViT backbone (last blocks trained) under our CATA head: experiment E14, runtime scorer for E15.

`VitCata` is used for training (scripts/finetune_backbone.py) and at run time (`VitCataScorer`), so both see the same model.
Only the trained parameters are saved; the frozen rest is the public pretrained backbone from Hugging Face.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.clip_cata import FeatureHead

BACKBONES = {  # Hugging Face id, normalisation mean, std
    "clip_b16": ("openai/clip-vit-base-patch16", [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]),
    "dinov2_base": ("facebook/dinov2-base", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}


class VitCata(nn.Module):
    """ViT frame features (last `blocks` blocks trainable) -> LayerNorm -> our CATA BiLSTM head."""

    def __init__(self, backbone: str, blocks: int) -> None:
        super().__init__()
        from transformers import AutoModel, CLIPModel

        self.kind = backbone
        if backbone.startswith("clip"):
            clip = CLIPModel.from_pretrained(BACKBONES[backbone][0])
            self.vit, self.proj = clip.vision_model, clip.visual_projection
            layers, tail, d = self.vit.encoder.layers, [self.vit.post_layernorm, self.proj], self.proj.out_features
        else:
            self.vit, self.proj = AutoModel.from_pretrained(BACKBONES[backbone][0]), None
            layers, tail, d = self.vit.encoder.layer, [self.vit.layernorm], 2 * self.vit.config.hidden_size
        self.requires_grad_(False)
        for m in list(layers[len(layers) - blocks:]) + tail:
            m.requires_grad_(True)
        self.norm = nn.LayerNorm(d)
        self.head = FeatureHead("cata", d_in=d)

    def frames(self, x: torch.Tensor) -> torch.Tensor:
        """[N, 3, 224, 224] -> [N, d] frame embeddings (CLIP: projected pooled token; DINOv2: CLS ++ mean patch, as in E5)."""
        if self.proj is not None:
            return self.proj(self.vit(pixel_values=x).pooler_output)
        h = self.vit(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)

    def forward(self, x: torch.Tensor, motion: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        f = self.norm(self.frames(x.flatten(0, 1)).float().view(b, t, -1))
        return self.head(f, motion)[0]




class VitCataScorer:
    """Average of several saved VitCata seeds; callable like `src.models.cata.score`: (rgb [16,224,224,3] uint8, motion [16])."""

    def __init__(self, files: list[str | Path], device: str = "cpu") -> None:
        os.environ.setdefault("HF_HOME", str(Path("cache/hf").resolve()))
        self.device, self.models, self.stats = device, [], []
        for f in files:
            saved = torch.load(f, map_location="cpu", weights_only=False)
            model = VitCata(saved["backbone"], saved["blocks"])
            missing = set(saved["trainable_state"]) - set(model.state_dict())
            assert not missing, f"unexpected keys in {f}: {sorted(missing)[:3]}"
            model.load_state_dict(saved["trainable_state"], strict=False)
            self.models.append(model.eval().to(device))
            self.stats.append(saved["motion_stats"])
        _, mean, std = BACKBONES[saved["backbone"]]
        self.mean, self.std = np.array(mean, np.float32), np.array(std, np.float32)
        self.name = f"{saved['backbone']} fine-tuned + CATA head"

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, motion: np.ndarray) -> tuple[float, np.ndarray]:
        x = torch.from_numpy((rgb.astype(np.float32) / 255.0 - self.mean) / self.std).permute(0, 3, 1, 2)[None].to(self.device)
        probs, attn = [], []
        for model, (mm, ms) in zip(self.models, self.stats):
            m = torch.from_numpy(((motion - mm) / ms).astype(np.float32))[None].to(self.device)
            f = model.norm(model.frames(x.flatten(0, 1)).float().view(1, 16, -1))
            logit, a = model.head(f, m)
            probs.append(torch.sigmoid(logit).item())
            attn.append(a[0].cpu().numpy())
        return float(np.mean(probs)), np.mean(attn, axis=0)

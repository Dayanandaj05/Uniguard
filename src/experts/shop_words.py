"""EXPERIMENTAL theft watch: does the picture look more like hiding goods or like shopping? (rule S6-C, off by default)

A frozen CLIP model compares eight frames of a window with two fixed groups of sentences. It was never trained on theft.
On one staged lab shop it caught fewer than half of the thefts (docs/build/EXPERIMENTS.md S6-C), so it may only say
"unusual behaviour", at level Watch: it never sounds an alarm and names nobody.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
NAME = "openai/clip-vit-base-patch16"
SETTINGS = ROOT / "configs" / "shop_words.json"  # sentences and threshold, written by scripts/mission_shop_words.py
FRAMES = 8


class ShopWords:
    """Same interface as the per-person module: `window(tracked, frames)`."""

    def __init__(self, device: str, settings: Path = SETTINGS) -> None:
        from transformers import CLIPModel, CLIPProcessor

        spec = json.loads(settings.read_text())
        self.threshold = float(spec["threshold"])
        self.sentences = [*spec["theft_sentences"], *spec["ordinary_sentences"]]
        self.theft = len(spec["theft_sentences"])
        self.device = device
        cached = {"cache_dir": ROOT / "cache" / "hf" / "hub", "local_files_only": True}
        self.model = CLIPModel.from_pretrained(NAME, **cached).eval().to(device)
        self.processor = CLIPProcessor.from_pretrained(NAME, **cached)

    @torch.no_grad()
    def score(self, frames: Sequence[np.ndarray]) -> float:
        """Highest share the theft sentences get in any of eight BGR frames."""
        picks = np.linspace(0, len(frames) - 1, FRAMES).astype(int)
        rgb = [cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in picks]
        inputs = self.processor(text=self.sentences, images=rgb, return_tensors="pt", padding=True).to(self.device)
        return float(self.model(**inputs).logits_per_image.softmax(-1)[:, :self.theft].sum(-1).max())

    def window(self, tracked: Mapping[str, Any], frames: Sequence[np.ndarray]) -> dict[str, dict[str, Any]]:
        return {"scene": {"class": "Suspicious", "p": self.score(frames), "whole_view": True}} if frames else {}

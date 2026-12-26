"""Raw video -> sliding windows -> cached-style features -> own violence score.

Frame sampling, motion energy and the MobileNetV2 embedding are imported from the preprocessing
script that produced the training features, so both paths run the same code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torchvision

from scripts.preprocess_rwf import SIZE, T, embed, motion_energy
from scripts.train_violence_kaggle import Head
from src.common.video import indexed
from src.features.windows import sample_indices, window_bounds


def read_frames(path: str | Path, indices: Sequence[int], seek_gap: int = 48) -> dict[int, np.ndarray]:
    """{frame index: BGR frame} for the wanted indices. Long gaps are seeked over instead of decoded, so reading a
    window late in a long video does not decode everything before it. Indices past the end are missing from the result."""
    out: dict[int, np.ndarray] = {}
    cap, pos = cv2.VideoCapture(str(path)), 0  # pos: the index the next read() returns
    for i in sorted({int(i) for i in indices}):
        if indexed(path) and (i < pos or i - pos > seek_gap):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            pos = i
        while pos < i and cap.grab():
            pos += 1
        ok, f = cap.read()
        if not ok:
            break
        pos += 1
        out[i] = f
    cap.release()
    return out


def to_rgb224(frame: np.ndarray) -> np.ndarray:
    """One BGR frame as the CATA model's input (before normalisation)."""
    return cv2.cvtColor(cv2.resize(frame, (SIZE, SIZE)), cv2.COLOR_BGR2RGB)


def read_windows(path: str | Path, bounds: Sequence[tuple[int, int]]) -> list[np.ndarray]:
    """RGB [16, 224, 224, 3] array per window."""
    wanted = [s + sample_indices(e - s) for s, e in bounds]
    got = read_frames(path, [int(i) for w in wanted for i in w])
    frames = {i: to_rgb224(f) for i, f in got.items()}
    return [np.stack([frames[int(j)] for j in w]) for w in wanted]


class ViolenceScorer:
    """Frozen MobileNetV2 features plus the mean score of the trained heads of one variant."""

    def __init__(self, run_dir: str | Path = "cache/uniguard_out", variant: str = "attn",
                 seeds: Sequence[int] = (0, 1, 2), device: str = "cpu") -> None:
        weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
        cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        if not cached.is_file():
            raise FileNotFoundError(f"MobileNetV2 weights not cached at {cached} (not downloading automatically)")
        self.device = device
        self.backbone = torchvision.models.mobilenet_v2(weights=weights).features.eval().to(device)
        self.heads = []
        for seed in seeds:
            meta = json.loads((Path(run_dir) / "results" / f"e1_{variant}_seed{seed}.json").read_text())
            head = Head(variant)
            head.load_state_dict(torch.load(Path(run_dir) / "ckpt" / f"{variant}_seed{seed}.pt", map_location="cpu"))
            self.heads.append((head.eval(), meta["motion_mu"], meta["motion_sd"]))

    def features(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(feats [16, 1280] float16, motion [16] float32) for one window."""
        return embed(self.backbone, rgb, self.device), motion_energy(rgb)

    @torch.no_grad()
    def score(self, feats: np.ndarray, motion: np.ndarray) -> tuple[float, np.ndarray | None]:
        """(violence score, mean attention [16] or None)."""
        x = torch.from_numpy(feats.astype(np.float32))[None]
        scores, attns = [], []
        for head, mu, sd in self.heads:
            logit, a = head(x, torch.from_numpy((motion - mu) / sd)[None])
            scores.append(float(torch.sigmoid(logit)))
            if a is not None:
                attns.append(a[0].numpy())
        return float(np.mean(scores)), (np.mean(attns, axis=0) if attns else None)

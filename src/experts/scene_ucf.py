"""The UCF-Crime scene model for review of a whole recording: normal against anomalous, in 32 segments.

VideoMAE-Base (Kinetics) and CLIP ViT-B/16 features of each segment into a small multiple-instance head
(mean of its 15 fold models), trained on UCF-Crime video-level labels. Frames are read and embedded by the
functions that produced the training features. It says which segments are worth a look, not when
anything happened, and it is never used in live mode.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "overnight"))
from ucf_extract import segment_features  # noqa: E402
from ucf_features import SEGMENTS, read_frames  # noqa: E402
from ucf_mil import MIL  # noqa: E402
from src.common.video import frame_count

PREREG = ROOT / "configs" / "prereg_ucf.json"
MIN_SECONDS = 5.0  # below one window, 32 "segments" would repeat the same few frames
HEAD = ROOT / "cache" / "overnight" / "ucf_mil" / "both_topk.pt"
CLIP_CACHE = ROOT / "cache" / "hf" / "hub"
VMAE_NAME, CLIP_NAME = "MCG-NJU/videomae-base-finetuned-kinetics", "openai/clip-vit-base-patch16"


def unit(x: np.ndarray) -> np.ndarray:
    """Each segment's features to length 1, as in training (scripts/overnight/ucf_mil.load)."""
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)


class SceneModel:
    def __init__(self, device: str | None = None, head: Path = HEAD) -> None:
        from transformers import CLIPVisionModelWithProjection, VideoMAEForVideoClassification

        if not head.is_file():
            raise FileNotFoundError(f"the scene model head is missing: {head.relative_to(ROOT)}")
        pre = json.loads(PREREG.read_text())
        if pre["chosen"] != "both_topk":
            raise ValueError(f"expected the both_topk head, configs/prereg_ucf.json names {pre['chosen']}")
        self.threshold = float(pre["threshold"])  # chosen on out-of-fold training scores, not on the test list
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.vmae = VideoMAEForVideoClassification.from_pretrained(VMAE_NAME, local_files_only=True).videomae
        self.clip = CLIPVisionModelWithProjection.from_pretrained(CLIP_NAME, local_files_only=True, cache_dir=CLIP_CACHE)
        self.vmae, self.clip = self.vmae.float().eval().to(self.device), self.clip.float().eval().to(self.device)
        self.heads = []
        for state in torch.load(head, map_location="cpu", weights_only=True):
            model = MIL(1280, "topk")
            model.load_state_dict(state)
            self.heads.append(model.eval())

    def features(self, segments: np.ndarray, progress: Callable[[float], None] | None = None):
        return segment_features(segments, self.vmae, self.clip, self.device, progress)

    @torch.no_grad()
    def from_features(self, vmae: np.ndarray, clip: np.ndarray) -> "tuple[float, np.ndarray]":
        """(video logit, logit of each segment), both the mean over the fold models."""
        x = np.concatenate([unit(vmae.astype(np.float32)), unit(clip.astype(np.float32))], -1)
        x = torch.from_numpy(x)[None]
        mask = torch.ones(1, x.shape[1], dtype=torch.bool)
        video = float(np.mean([float(m(x, mask)[0]) for m in self.heads]))
        each = np.mean([m.out(m.body(x))[0, :, 0].numpy() for m in self.heads], axis=0)
        return video, each

    def review(self, video: str | Path, progress: Callable[[float], None] | None = None) -> dict[str, Any]:
        """Score a whole recording. Raises ValueError when it cannot be read or is too short."""
        cap = cv2.VideoCapture(str(video))
        frames, fps = frame_count(video), cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        if frames / fps < MIN_SECONDS:
            raise ValueError(f"the recording is shorter than {MIN_SECONDS:.0f} seconds")
        segments = read_frames(Path(video))
        if segments is None:
            raise ValueError("no frames could be read")
        logit, each = self.from_features(*self.features(segments, progress))
        sigmoid = lambda v: float(1 / (1 + np.exp(-v)))
        edges = np.linspace(0, frames, SEGMENTS + 1) / fps
        top = np.argsort(-each)[:5]
        return {"score": sigmoid(logit), "threshold": sigmoid(self.threshold), "anomalous": logit >= self.threshold,
                "duration": round(frames / fps, 1), "segment_seconds": round(frames / fps / SEGMENTS, 2),
                "segments": [{"start": round(float(edges[i]), 1), "end": round(float(edges[i + 1]), 1),
                              "score": sigmoid(float(each[i]))} for i in sorted(top.tolist())],
                "all_segment_scores": [round(sigmoid(float(v)), 4) for v in each]}

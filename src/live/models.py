"""Load the pinned models once and give them frames from memory instead of from a video file.

Every score comes from the same code as file analysis: the scorers below only choose which buffered
frames to hand over, using the same sampling functions.
"""
from __future__ import annotations

import hashlib
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

from scripts.preprocess_rwf import motion_energy
from scripts.run_pipeline import alert_config
from src.experts.suspicious import SuspiciousExpert
from src.features.runtime import to_rgb224
from src.features.windows import sample_indices
from src.frontend.tracks import deepsort_tracker, yolo_pose_detector
from src.person.fall_classifier import load_fall_model
from src.live.turns import FairLock

ROOT = Path(__file__).resolve().parents[2]


def check_weights(pinned: Mapping[str, Any]) -> None:
    """Refuse to start on weights that are not the ones the thresholds were chosen for."""
    for name, path in pinned["weights"].items():
        file = ROOT / path
        if file.is_dir():
            file = file / "final.pt" if (file / "final.pt").is_file() else file / "model.safetensors"
        if not file.is_file():
            raise FileNotFoundError(f"missing {name} weights: {path}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != pinned["sha256"][name]:
            raise ValueError(f"{path} is not the {name} file named in the model config")


class LiveSuspicious(SuspiciousExpert):
    """The per-person module reading a window's frames from memory."""

    def __init__(self, weights: Path, device: str) -> None:
        super().__init__("", {}, weights, device=device)
        self._window: Sequence[np.ndarray] = ()

    def _frames(self, picks: list[int]) -> list[np.ndarray]:
        return [self._window[p] for p in picks]

    def window(self, tracked: Mapping[str, Any], frames: Sequence[np.ndarray]) -> dict[str, dict[str, Any]]:
        """Scores per person; `frames` are the processed frames `tracked` describes."""
        self.tracked, self._window = tracked, frames
        return self(0, len(frames)) if frames else {}


class LiveModels:
    """Pose detector, violence scorer, fall classifier and per-person model, with their thresholds."""

    def __init__(self, config: str | Path, device: str | None = None) -> None:
        pinned = yaml.safe_load((ROOT / config).read_text())
        check_weights(pinned)
        self.version = str(pinned["name"])
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.gpu = FairLock()  # the Apple GPU must not be used from two threads at once; in turns, so neither starves
        self._violence_lock = threading.Lock()
        weights, th = pinned["weights"], pinned["thresholds"]
        self.kind = pinned.get("violence_model", "cata")
        if self.kind == "videomae":
            from src.experts.violence_videomae import VideoMAEScorer

            self._violence = VideoMAEScorer(ROOT / weights["violence"], "cpu")  # CPU, as in file analysis
            self.violence_name = f"VideoMAE-{self._violence.info['size'].title()} (fine-tuned)"
        else:
            from src.models.cata import load_cata

            self._violence = load_cata(ROOT / weights["violence"], "cpu")
            self.violence_name = "CATA CNN-LSTM"
        self.detect = yolo_pose_detector(ROOT / weights["pose"], self.device)
        if pinned.get("suspicious_model") == "scene":  # optional: the whole-view scene model
            from src.experts.scene_live import LiveScene

            self.suspicious = LiveScene(ROOT / weights["suspicious"], self.device)
        else:
            self.suspicious = LiveSuspicious(ROOT / weights["suspicious"], self.device)
        self.suspicious.threshold = th["suspicious"]
        self._shop: Any = None
        fall = load_fall_model(ROOT / weights["fall"])
        self.fall_model = None if fall is None else dict(fall, threshold=th["fall"])
        self.fall_video = None
        if "fall_video_full" in weights:  # the default since 27 Dec (EXPERIMENTS.md S10-F)
            from src.experts.fall_videomae import VideoFall

            self.fall_video = VideoFall(ROOT / weights["fall_video_full"], ROOT / weights["fall_video_crop"], self.device)
        self.alert_cfg = replace(alert_config(str(ROOT / "configs" / "cata_thresholds.json")),
                                 t1_potential=th["violence_potential"], t2_critical=th["violence_critical"],
                                 release_threshold=th["violence_potential"] * 2 / 3)
        self.thresholds = dict(th)

    def suspicious_for(self, mode: str) -> Any:
        """The experimental module a camera asked for, or None. The shop model is loaded when first wanted."""
        if mode == "shop":
            if self._shop is None:
                from src.experts.shop_words import ShopWords

                self._shop = ShopWords(self.device)
            return self._shop
        return self.suspicious if mode == "person" else None

    def new_tracker(self) -> Any:
        return deepsort_tracker()

    def warm_up(self, tracker: Any, shape: tuple[int, int] = (720, 1280)) -> None:
        """One dummy pass, so the first real window is not slow."""
        frame = np.zeros((*shape, 3), np.uint8)
        with self.gpu:
            self.detect(frame)
        self.violence([frame] * 16)

    def _cata_input(self, frames: Sequence[np.ndarray]) -> "tuple[np.ndarray, np.ndarray]":
        rgb = np.stack([to_rgb224(frames[i]) for i in sample_indices(len(frames))])
        return rgb, motion_energy(rgb)

    def violence(self, frames: Sequence[np.ndarray]) -> "tuple[float, np.ndarray | None]":
        """(score, attention) for all frames of one window."""
        with self._violence_lock:
            if self.kind == "videomae":
                from src.experts.violence_videomae import window_indices

                return self._violence([frames[i] for i in window_indices(len(frames))])
            from src.models.cata import score

            return score(self._violence, *self._cata_input(frames))

    def violence_picks(self, count: int) -> "Sequence[int]":
        """Which of a window's frames the violence model looks at."""
        if self.kind == "videomae":
            from src.experts.violence_videomae import window_indices

            return window_indices(count)
        return sample_indices(count)

    def heat(self, frames: Sequence[np.ndarray]) -> "tuple[np.ndarray, np.ndarray]":
        """(frame positions, heatmaps) of where the violence model looked."""
        with self._violence_lock:
            if self.kind == "videomae":
                from src.experts.violence_videomae import window_indices

                picks = window_indices(len(frames))
                return picks, self._violence.heat([frames[i] for i in picks])
            from src.xai.gradcam import gradcam

            picks = sample_indices(len(frames))
            return picks, gradcam(self._violence.backbone, [(self._violence.head, 0.0, 1.0)], *self._cata_input(frames))

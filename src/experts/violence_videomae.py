"""Live scorer for the overnight VideoMAE violence model, with the same interface as the CATA scorer.

`violence(i)` returns (probability, attention over 16 frames); `.name .bounds .frames .heat` as in
scripts/run_pipeline.load_violence. The weights folder holds `final.pt` and `cv.json` (written by
scripts/overnight/violence.py): backbone size, head, person crop, flip averaging.
Heatmap: gradient x activation on the patch tokens (the transformer counterpart of Grad-CAM).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.overnight.violence import ViolenceVideoMAE, tensors  # noqa: E402
from src.common.video import frame_count, seek  # noqa: E402
from src.features.windows import window_bounds  # noqa: E402


def person_box(frames: list[np.ndarray], detector) -> tuple[float, float, float, float] | None:
    """Union box of people over 8 of the 16 frames (fractions), padded 10%; None when fewer than 2 are ever seen."""
    boxes = [r.boxes.xyxy.cpu().numpy() for r in detector.predict(frames[1::2], classes=[0], conf=0.25, verbose=False)]
    if max(len(b) for b in boxes) < 2:
        return None
    b = np.concatenate(boxes)
    h, w = frames[0].shape[:2]
    x1, y1, x2, y2 = b[:, 0].min() / w, b[:, 1].min() / h, b[:, 2].max() / w, b[:, 3].max() / h
    px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    return max(0, x1 - px), max(0, y1 - py), min(1, x2 + px), min(1, y2 + py)


def window_indices(n: int) -> np.ndarray:
    """The 16 frames of a clip of n frames as in training: 16 of 32 uniformly spaced frames."""
    return np.linspace(0, max(n - 1, 0), 32).round().astype(int)[np.linspace(0, 31, 16).round().astype(int)]


def as_cached(frame: np.ndarray) -> np.ndarray:
    """The training cache of one frame: short side 256 (area filter), then a JPEG round trip at quality 92."""
    s = 256 / min(frame.shape[:2])
    small = cv2.resize(frame, (round(frame.shape[1] * s), round(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], 1)


class VideoMAEScorer:
    """The model alone: 16 BGR frames of one window -> probability, frame attention, heatmaps."""

    def __init__(self, folder: str | Path, device: str = "cpu") -> None:
        folder = Path(folder)
        weights = folder / "final.pt"
        if not weights.is_file() or not (folder / "cv.json").is_file():
            raise FileNotFoundError(f"{folder} needs final.pt and cv.json")
        self.info = json.loads((folder / "cv.json").read_text())
        self.device = device
        self.model = ViolenceVideoMAE(self.info["size"], self.info["head"], pretrained=False)
        self.model.norm = torch.nn.LayerNorm(self.model.backbone.config.hidden_size)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        self.model.to(device).eval()
        self._detector = None
        if self.info["crop"]:
            from ultralytics import YOLO
            self._detector = YOLO("weights/yolov8n.pt")

    def prepare(self, frames: list[np.ndarray]) -> torch.Tensor:
        """[1, 16, 224, 224, 3] RGB uint8, cropped to the people when the model was trained that way."""
        frames = [as_cached(f) for f in frames]
        box = person_box(frames, self._detector) if self._detector is not None else None
        if box is not None:
            h, w = frames[0].shape[:2]
            x1, y1, x2, y2 = box
            frames = [f[int(y1 * h):max(int(y2 * h), int(y1 * h) + 8), int(x1 * w):max(int(x2 * w), int(x1 * w) + 8)]
                      for f in frames]
        rgb = np.stack([cv2.resize(f, (224, 224)) for f in frames])[..., ::-1]
        return torch.from_numpy(rgb.copy())[None]

    def __call__(self, frames: list[np.ndarray]) -> tuple[float, np.ndarray]:
        x = self.prepare(frames)
        probs, attn = [], None
        with torch.no_grad():
            for clip in [x, x.flip(3)] if self.info["tta_flip"] else [x]:
                logit, a = self.model(*tensors(clip, self.device))
                probs.append(torch.sigmoid(logit).item())
                attn = a if attn is None else attn
        steps = np.full(8, 1 / 8) if attn is None else attn[0].cpu().numpy().reshape(-1)[:8]
        return float(np.mean(probs)), np.repeat(steps, 2) / 2

    def heat(self, frames: list[np.ndarray]) -> np.ndarray:
        """[16, 224, 224] in 0..1 over the whole frame (zero outside the crop)."""
        box = person_box(frames, self._detector) if self._detector is not None else None
        x, motion = tensors(self.prepare(frames), self.device)
        caught: dict[str, torch.Tensor] = {}

        def keep(module, args, output):
            caught["tokens"] = output.last_hidden_state
            caught["tokens"].retain_grad()

        hook = self.model.backbone.register_forward_hook(keep)
        try:
            with torch.enable_grad():
                logit, _ = self.model(x.requires_grad_(True), motion)
                self.model.zero_grad(set_to_none=True)
                logit.sum().backward()
        finally:
            hook.remove()
        t = caught["tokens"]
        cam = torch.relu((t.grad * t).sum(-1)).reshape(8, 14, 14).detach().float().cpu().numpy()
        self.model.zero_grad(set_to_none=True)
        cam = cam / (cam.max() + 1e-8)
        x1, y1, x2, y2 = box or (0.0, 0.0, 1.0, 1.0)
        a, b, c, d = int(x1 * 224), int(y1 * 224), max(int(x2 * 224), int(x1 * 224) + 1), max(int(y2 * 224), int(y1 * 224) + 1)
        out = np.zeros((16, 224, 224), np.float32)
        for i in range(16):
            out[i, b:d, a:c] = cv2.resize(cam[i // 2], (c - a, d - b))
        return out


def read_frames(video: Path, start: int, end: int) -> list[np.ndarray]:
    """The 16 BGR frames of one window (see window_indices), full size."""
    cap = cv2.VideoCapture(str(video))
    seek(cap, video, start)
    want = (start + window_indices(end - start)).tolist()
    got: dict[int, np.ndarray] = {}
    for i in range(start, want[-1] + 1):
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            got[i] = f
    cap.release()
    if not got:
        raise ValueError(f"no frames in window {start}-{end}")
    keys = np.array(sorted(got))
    return [got[int(keys[np.abs(keys - w).argmin()])] for w in want]


def videomae_violence(video: Path, folder: str | Path, device: str) -> Callable:
    """The pipeline scorer for one video; raises FileNotFoundError when the weights are not there."""
    model = VideoMAEScorer(folder, device)
    cap = cv2.VideoCapture(str(video))
    bounds = window_bounds(frame_count(video), cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    def violence(i: int):
        return model(read_frames(video, *bounds[i]))

    def heat(start: int, end: int):
        return start + window_indices(end - start), model.heat(read_frames(video, start, end))

    violence.name = f"VideoMAE-{model.info['size'].title()} (fine-tuned)"
    violence.bounds, violence.heat = bounds, heat
    violence.frames = lambda i: np.stack([cv2.resize(f, (224, 224)) for f in read_frames(video, *bounds[i])])[..., ::-1]
    return violence

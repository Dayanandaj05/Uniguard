"""Person front-end: YOLOv8-pose detections linked into tracks by DeepSORT.

One detector supplies both boxes and COCO-17 keypoints. Frames where a track is not seen hold
all-zero keypoints (confidence 0), which the pose rules read as "unknown", never "safe".
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

# (box as [left, top, width, height], confidence, keypoints [17, 3])
Detection = tuple[list[float], float, np.ndarray]
Detector = Callable[[np.ndarray], Sequence[Detection]]


def yolo_pose_detector(weights: str | Path, device: str, conf: float = 0.25, imgsz: int = 640) -> Detector:
    """Wrap a local YOLOv8-pose checkpoint as a per-frame detector."""
    if not Path(weights).is_file():
        raise FileNotFoundError(f"Pose weights not found: {weights} (not downloading automatically)")
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def detect(frame: np.ndarray) -> list[Detection]:
        res = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        kpts = res.keypoints.data.cpu().numpy()
        return [([float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], float(s), k)
                for b, s, k in zip(boxes, scores, kpts)]

    return detect


def _ensure_pkg_resources() -> None:
    """deep-sort-realtime imports `pkg_resources`, which newer setuptools no longer ships.

    Provide the single function it uses (locating its bundled weights) instead of pinning setuptools.
    """
    try:
        import pkg_resources  # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("pkg_resources")
        shim.resource_filename = lambda package, name: str(
            Path(importlib.import_module(package).__file__).parent / name)
        sys.modules["pkg_resources"] = shim


def deepsort_tracker() -> Any:
    """DeepSORT with its bundled appearance embedder (no download)."""
    _ensure_pkg_resources()
    from deep_sort_realtime.deepsort_tracker import DeepSort

    import torch

    tracker = DeepSort(max_age=30, n_init=3, embedder="mobilenet", half=False,
                       embedder_gpu=torch.cuda.is_available())
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        _embedder_on(tracker.embedder, "mps")
    return tracker


def _embedder_on(embedder: Any, device: str) -> None:
    """Run DeepSORT's appearance network on `device` (the library only knows CUDA, so on a Mac it ran on the CPU
    and took about 90% of the tracking time). Same weights, same full precision, same output up to rounding."""
    import torch

    embedder.model.to(device)

    @torch.no_grad()
    def predict(np_images: list) -> list:
        feats = []
        prepared = [embedder.preprocess(img) for img in np_images]
        for i in range(0, len(prepared), embedder.max_batch_size):
            batch = torch.cat(prepared[i:i + embedder.max_batch_size], dim=0).to(device)
            feats.extend(embedder.model.forward(batch).cpu().numpy())
        return feats

    embedder.predict = predict


CHUNK, EMBED_BATCH = 16, 64  # frames whose appearance features are computed together


def track_video(path: str | Path, detector: Detector, tracker: Any) -> dict[str, Any]:
    """Run detection and tracking over a whole video.

    Returns fps, num_frames, frame size and, per confirmed track, keypoints [T, 17, 3] and boxes
    (`[x1, y1, x2, y2]` or None for each frame).
    """
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    seen: dict[str, dict[int, tuple[list[float], np.ndarray]]] = {}
    confirmed: set[str] = set()
    n, size = 0, (0, 0)
    embedder = getattr(tracker, "embedder", None)
    if embedder is not None:
        embedder.max_batch_size = max(embedder.max_batch_size, EMBED_BATCH)
    done = False
    while not done:
        chunk = []  # CHUNK frames with their detections: appearance features are computed for the whole chunk at once
        while len(chunk) < CHUNK:
            ok, frame = cap.read()
            if not ok:
                done = True
                break
            dets = list(detector(frame))
            raw = [(b, s, "person") for b, s, _ in dets]
            valid = [d for d in raw if d[0][2] > 0 and d[0][3] > 0]  # the filter DeepSORT itself applies
            chunk.append((frame, dets, raw, tracker.crop_bb(frame, valid)[0] if embedder is not None else []))
        feats = embedder.predict([c for *_, crops in chunk for c in crops]) if embedder is not None and chunk else []
        at = 0
        for frame, dets, raw, crops in chunk:
            embeds = feats[at:at + len(crops)] if embedder is not None else None
            at += len(crops)
            size = (frame.shape[1], frame.shape[0])
            given = {} if embeds is None else {"embeds": embeds}  # trackers without an embedder compute their own
            tracks = tracker.update_tracks(raw, frame=frame, others=[k for _, _, k in dets], **given)
            for t in tracks:
                if t.time_since_update != 0:
                    continue  # predicted only: no detection in this frame
                kpts = t.get_det_supplementary()
                if kpts is None:
                    continue
                x1, y1, x2, y2 = (float(v) for v in t.to_ltrb(orig=True))
                seen.setdefault(str(t.track_id), {})[n] = ([x1, y1, x2, y2], np.asarray(kpts, dtype=np.float32))
                if t.is_confirmed():
                    confirmed.add(str(t.track_id))
            n += 1
    cap.release()
    if n == 0:
        raise ValueError(f"no frames decoded: {Path(path).name}")

    ids, keypoints, boxes = [], [], []
    for tid, frames in seen.items():
        if tid not in confirmed:
            continue  # short-lived false detections never get confirmed
        arr = np.zeros((n, 17, 3), dtype=np.float32)
        box: list[list[float] | None] = [None] * n
        for i, (b, k) in frames.items():
            arr[i], box[i] = k, b
        ids.append(tid)
        keypoints.append(arr)
        boxes.append(box)
    return {"fps": fps, "num_frames": n, "width": size[0], "height": size[1],
            "track_ids": ids, "tracks": keypoints, "boxes": boxes}


def to_json(result: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """JSON-ready copy of a `track_video` result."""
    tracks = [np.round(t, 3).tolist() for t in result["tracks"]]
    return {**result, "tracks": tracks, **extra}

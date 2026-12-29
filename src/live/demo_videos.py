"""Videos added to the demo while it runs: checked, copied, and played as if they were the camera.

A zone drawn on a video is kept under the checksum of the file, so the same video has it again next time.
Only the zone is kept, never a result.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

import cv2

from src.rules.zones import CameraRules, validate

SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")
MAX_BYTES = 1_000_000_000
SHORT_S = 16.0  # a shorter video is repeated without a pause up to this length: one decision needs 5 s of video
ZONES = Path(__file__).resolve().parents[2] / "cache" / "demo_zones.json"


class Refused(Exception):
    """The file cannot be played; the message says why, in plain words."""


@dataclass
class Video:
    path: Path
    name: str
    key: str
    seconds: float
    repeat: int


def save(name: str, data: BinaryIO, folder: Path) -> Video:
    """Copy an uploaded file and check that it is a video. The given name is only shown, never used as a path."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUFFIXES:
        raise Refused("Choose a video file (MP4, MOV, AVI or MKV).")
    folder.mkdir(parents=True, exist_ok=True)
    path, size, digest = folder / f"{uuid.uuid4().hex[:12]}{suffix}", 0, hashlib.sha256()
    with path.open("wb") as out:
        while chunk := data.read(1 << 20):
            size += len(chunk)
            if size > MAX_BYTES:
                break
            digest.update(chunk)
            out.write(chunk)
    try:
        if size > MAX_BYTES:
            raise Refused("This file is larger than 1 GB.")
        seconds = duration(path)
    except Refused:
        path.unlink(missing_ok=True)
        raise
    return Video(path, Path(name).name[:80], digest.hexdigest(), seconds, max(1, math.ceil(SHORT_S / seconds)))


def duration(path: Path) -> float:
    """Length in seconds of a video that can be read."""
    capture = cv2.VideoCapture(str(path))
    try:
        ok = capture.isOpened() and capture.read()[0]
        fps, frames = capture.get(cv2.CAP_PROP_FPS) or 30.0, capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()
    if not ok:
        raise Refused("This video cannot be played. Try an MP4 file.")
    if frames <= 0:  # the file does not say: play it once
        return SHORT_S
    if frames / fps < 0.5:
        raise Refused("This video is too short.")
    return round(frames / fps, 2)


def rules_for(key: str) -> CameraRules:
    """Settings kept for this video, or none."""
    return validate(_kept().get(key) or {})


def with_zone(rules: CameraRules, polygon: list[list[float]] | None) -> CameraRules:
    """The same settings with one entry zone, or with none."""
    data: dict[str, Any] = asdict(rules)
    # movers: a person who is small or seen from above is followed by movement too, as in the CAVIAR settings
    data.update(movers=polygon is not None,
                zones=[] if polygon is None else [{"name": "zone", "polygon": polygon, "entry": True}])
    return validate(data)


def remember(key: str, rules: CameraRules) -> None:
    kept = _kept()
    kept[key] = {"movers": rules.movers, "zones": [asdict(z) for z in rules.zones]}
    ZONES.parent.mkdir(parents=True, exist_ok=True)
    ZONES.write_text(json.dumps(kept, indent=1))


def _kept() -> dict[str, Any]:
    try:
        return json.loads(ZONES.read_text())
    except (FileNotFoundError, ValueError):
        return {}

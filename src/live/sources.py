"""Where frames come from: a webcam, an RTSP camera, or a file replayed at its own speed.

All three look the same to the engine: `open()`, `read()` -> (BGR frame, timestamp in seconds) or None
when nothing can be read, and `close()`. Timestamps are what windows are cut by. A camera's are the
arrival time; a file's are its own frame times, delivered no faster than real time.
"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

Frame = tuple[np.ndarray, float]


def mask_url(text: str) -> str:
    """Hide the password of any URL in `text`, so it never reaches a log or the screen."""
    return re.sub(r"(\w+://[^/\s:@]+):[^\s]*@", r"\1:***@", text)


class Source:
    """One video input."""

    finite = False  # True when the input ends by itself and should not be reopened

    def __init__(self, label: str) -> None:
        self.label = mask_url(label)

    def open(self) -> bool:
        raise NotImplementedError

    def read(self) -> Frame | None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class CaptureSource(Source):
    """A webcam index or an RTSP URL read through OpenCV."""

    def __init__(self, target: int | str, label: str, read_timeout_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(label)
        self.target, self.clock = target, clock
        self.timeout_ms = int(read_timeout_s * 1000)
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        self.close()
        if isinstance(self.target, str):
            params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.timeout_ms]
            self.cap = cv2.VideoCapture(self.target, cv2.CAP_FFMPEG, params)
        else:
            self.cap = cv2.VideoCapture(self.target)
        return self.cap.isOpened()

    def read(self) -> Frame | None:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return (frame, self.clock()) if ok else None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


MIN_FPS = 8.0


class FileSource(Source):
    """A video file played as if it were a camera."""

    def __init__(self, path: str | Path, loop: bool = False, speed: float = 1.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.path = Path(path)
        super().__init__(f"file {self.path.name}")
        self.loop, self.speed, self.sleep = loop, speed, sleep
        self.finite = not loop
        self.cap: cv2.VideoCapture | None = None
        self.fps = 30.0
        self.count = 0  # frames delivered so far, over all loops
        self.started: float | None = None
        self.each, self._left, self._frame = 1, 0, None  # very slow videos show each picture more than once

    def open(self) -> bool:
        self.close()
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            return False
        native = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
        # one decision needs 16 pictures in 5 seconds; below 8 a second each picture is delivered again
        self.each, self._left = max(1, math.ceil(MIN_FPS / native - 1e-6)), 0
        self.fps = native * self.each
        return True

    def read(self) -> Frame | None:
        if self.cap is None:
            return None
        if self._left:
            frame, self._left = self._frame, self._left - 1
        else:
            ok, frame = self.cap.read()
            if not ok:
                if not (self.loop and self.count and self.open()):
                    return None
                ok, frame = self.cap.read()
                if not ok:
                    return None
            self._frame, self._left = frame, self.each - 1
        ts = self.count / self.fps
        self.count += 1
        if self.speed > 0:  # deliver each frame when a camera would have
            now = time.monotonic()
            if self.started is None:
                self.started = now - ts / self.speed
            wait = self.started + ts / self.speed - now
            if wait > 0:
                self.sleep(wait)
        return frame, ts

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def make_source(spec: str, loop: bool = False, speed: float = 1.0, read_timeout_s: float = 5.0) -> Source:
    """A source from "webcam:0", "rtsp://..." or "file:PATH"."""
    if spec.startswith("webcam:"):
        index = int(spec.split(":", 1)[1])
        return CaptureSource(index, f"webcam {index}")
    if spec.startswith(("rtsp://", "rtsps://")):
        return CaptureSource(spec, spec, read_timeout_s)
    if spec.startswith("demo:"):
        from src.live.playlist import PlaylistSource

        return PlaylistSource(spec.split(":", 1)[1], loop, speed)
    if spec.startswith("file:"):
        path = Path(spec.split(":", 1)[1])
        if not path.is_file():
            raise FileNotFoundError(f"no such video file: {path.name}")
        return FileSource(path, loop, speed)
    raise ValueError('source must be "webcam:N", "rtsp://...", "file:PATH" or "demo:PLAYLIST.json"')

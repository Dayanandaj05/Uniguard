"""Demo mode: licensed clips played one after another as if they were one camera (no network, no webcam).

The playlist is a JSON list; each item has `file`, `title`, `credit` and optionally `rules` (the camera
settings of that scene, as the setup screen saves them), `repeat` and `simulated`. Stream time jumps by
GAP_S between items, which the engine already treats as an interrupted camera: tracker, windows and alert
states start again, so nothing carries over from one scene to the next.

With `"stay": true` in the playlist a scene repeats until another one is chosen, and videos can be added while it runs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from src.live.sources import FileSource, Frame, Source
from src.rules.zones import CameraRules, validate

GAP_S = 12.0  # longer than a window stride and than the video kept after an alert


class PlaylistSource(Source):
    def __init__(self, playlist: str | Path, loop: bool = False, speed: float = 1.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        super().__init__("demo")
        settings = json.loads(Path(playlist).read_text())
        self.items: list[dict[str, Any]] = settings["clips"]
        self.stay = bool(settings.get("stay"))
        root = Path(playlist).resolve().parent
        for item in self.items:
            item["path"] = root / item["file"]
            item["camera_rules"] = validate(item.get("rules") or {})
        missing = [i["file"] for i in self.items if not i["path"].is_file()]
        if missing or not self.items:
            raise FileNotFoundError(f"demo clips missing: {', '.join(missing) or 'the playlist is empty'}")
        self.loop, self.speed, self.sleep = loop, speed, sleep
        self.finite = not loop
        self.fps = 30.0
        self.starts: list[tuple[float, int]] = []  # (stream time, item) of every clip begun
        self._next = 0  # clips begun so far
        self._file: FileSource | None = None
        self._left = 0  # repeats of the current clip still to play
        self._offset = 0.0
        self._last = 0.0
        self.credit: str | None = None
        self._jumping = False
        self._wanted: int | None = None  # scene asked for with jump(), begun at the next read

    @property
    def playing(self) -> int | None:
        """Index of the scene on screen."""
        return self.starts[-1][1] if self.starts else None

    def scenes(self) -> list[str]:
        """Short names of the scenes, for the buttons."""
        return [str(i.get("short") or f"Scene {n}") for n, i in enumerate(self.items, 1) if not i.get("added")]

    def added(self) -> list[dict[str, Any]]:
        """Videos added while running: their scene number and name."""
        return [{"index": n, "name": i["title"]} for n, i in enumerate(self.items) if i.get("added")]

    def add(self, path: Path, name: str, rules: CameraRules, repeat: int = 1) -> int:
        """Add a video at the end of the list; returns its scene number."""
        self.items.append({"file": path.name, "path": path, "title": name, "camera_rules": rules, "repeat": repeat, "added": True})
        return len(self.items) - 1

    def drawn(self) -> bool:
        """Whether the scene on screen has a zone drawn by the operator."""
        return self.playing is not None and bool(self.items[self.playing].get("drawn"))

    def begun(self, ts: float) -> float:
        """Stream time at which the scene that `ts` belongs to began."""
        return next((start for start, _ in reversed(self.starts) if ts >= start - 1e-6), 0.0)

    def jump(self, index: int) -> None:
        """Start scene `index` now, from its beginning."""
        if not 0 <= index < len(self.items):
            raise ValueError("There is no scene with that number.")
        self._wanted = index

    def open(self) -> bool:
        return self._file is not None or self._begin()

    def _begin(self) -> bool:
        if self.stay and self.starts and not self._jumping:
            self._next = self.starts[-1][1]  # the same scene again
        self._jumping = False
        if self._next >= len(self.items) and not self.loop:
            return False
        index = self._next % len(self.items)
        item = self.items[index]
        self._file = FileSource(item["path"], False, self.speed, self.sleep)
        if not self._file.open():
            raise FileNotFoundError(f"cannot read demo clip {item['file']}")
        self.fps, self._left = self._file.fps, int(item.get("repeat", 1)) - 1
        self._offset = self._last + GAP_S if self.starts else 0.0
        self._next += 1
        self.starts.append((self._offset, index))
        self.credit = item.get("credit")
        mark = " (SIMULATED)" if item.get("simulated") else ""
        self.label = f"{item['title']}{mark}" if self.stay else f"Demo {index + 1} of {len(self.items)}: {item['title']}{mark}"
        return True

    def read(self) -> Frame | None:
        while self._file is not None:
            wanted, self._wanted = self._wanted, None
            if wanted is not None:
                self._file.close()
                self._next, self._jumping = wanted, True
                self._begin()
            got = self._file.read()
            if got is not None:
                self._last = self._offset + got[1]
                return got[0], self._last
            if self._left > 0:  # the same scene again, with time running on
                self._left -= 1
                self._offset = self._last + 1.0 / self.fps
                self._file = FileSource(self._file.path, False, self.speed, self.sleep)
                self._file.open()
            elif not self._begin():
                return None
        return None

    def rules_at(self, ts: float) -> CameraRules:
        """Camera settings of the clip that stream time `ts` belongs to."""
        index = next((i for start, i in reversed(self.starts) if ts >= start - 1e-6), 0)
        return self.items[index]["camera_rules"]

    def close(self) -> None:
        if self._file is not None:
            self._file.close()

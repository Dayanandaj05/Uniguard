"""A thread that keeps running: if its step raises, the fault is counted, logged and the worker restarts."""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

log = logging.getLogger("uniguard.live")


class Worker(threading.Thread):
    """Calls `step` until stopped. After an exception it calls `restart` (to rebuild state) and carries on."""

    def __init__(self, name: str, step: Callable[[], None], stop: threading.Event,
                 restart: Callable[[], None] | None = None) -> None:
        super().__init__(name=name, daemon=True)
        self.step, self.stopping, self.restart = step, stop, restart
        self.restarts = 0
        self.last_error: str | None = None
        self.beat = time.monotonic()

    def run(self) -> None:
        while not self.stopping.is_set():
            try:
                self.step()
                self.beat = time.monotonic()
            except Exception as exc:  # a live system must outlive one bad frame or window
                self.restarts += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.exception("worker %s failed; restarting", self.name)
                self.stopping.wait(min(0.5 * self.restarts, 5.0))
                if self.restart is not None:
                    try:
                        self.restart()
                    except Exception:
                        log.exception("worker %s could not be rebuilt", self.name)

    def health(self) -> dict:
        return {"alive": self.is_alive(), "restarts": self.restarts, "last_error": self.last_error}

"""A lock that serves threads in the order they asked.

The Apple GPU takes one thread at a time. An ordinary lock may be taken again at once by the thread that just let it go:
with many people in view the tracker did that frame after frame, and the scoring models waited for seconds.
"""
from __future__ import annotations

import threading
from collections import deque


class FairLock:
    """Use as `with lock:`. Not re-entrant, like threading.Lock."""

    def __init__(self) -> None:
        self._guard, self._waiting, self._taken = threading.Lock(), deque(), False

    def acquire(self) -> bool:
        with self._guard:
            if not self._taken and not self._waiting:
                self._taken = True
                return True
            turn = threading.Event()
            self._waiting.append(turn)
        turn.wait()  # `release` hands the lock over without freeing it in between
        return True

    def release(self) -> None:
        with self._guard:
            if not self._taken:
                raise RuntimeError("release of a lock that is not held")
            if self._waiting:
                self._waiting.popleft().set()
            else:
                self._taken = False

    def __enter__(self) -> "FairLock":
        self.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()

"""Small thread-safe containers: a queue that drops its oldest item, and a ring kept by time."""
from __future__ import annotations

import threading
from collections import deque
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class DropQueue(Generic[T]):
    """A bounded queue that never blocks the producer: when full, the oldest item goes and is counted.

    This is what stops delay from growing: a slow consumer always works on something recent.
    """

    def __init__(self, size: int) -> None:
        self.size, self.dropped = size, 0
        self._items: deque[T] = deque()
        self._ready = threading.Condition()

    def put(self, item: T) -> T | None:
        """Add an item; returns the one that had to be dropped to make room, if any."""
        with self._ready:
            old = None
            if len(self._items) >= self.size:
                old = self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            self._ready.notify()
            return old

    def get(self, timeout: float = 0.2) -> T | None:
        """The oldest item, or None if nothing arrives in time."""
        with self._ready:
            if not self._items:
                self._ready.wait(timeout)
            return self._items.popleft() if self._items else None

    def clear(self) -> None:
        with self._ready:
            self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


class TimedRing:
    """(timestamp, item) pairs of the last `seconds`."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._items: deque[tuple[float, Any]] = deque()
        self._lock = threading.Lock()

    def add(self, ts: float, item: Any) -> None:
        with self._lock:
            self._items.append((ts, item))
            while self._items and self._items[0][0] < ts - self.seconds:
                self._items.popleft()

    def between(self, start: float, end: float) -> list[tuple[float, Any]]:
        """Pairs with start <= timestamp < end (a microsecond of slack for float frame times)."""
        with self._lock:
            return [(t, x) for t, x in self._items if start - 1e-6 <= t < end - 1e-6]

    def last_ts(self) -> float | None:
        with self._lock:
            return self._items[-1][0] if self._items else None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

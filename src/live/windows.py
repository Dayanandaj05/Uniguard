"""Cut 5 s windows from a stream of timestamps (frame rates of cameras vary, so frames are not counted)."""
from __future__ import annotations


class WindowClock:
    """`push(ts)` returns the windows that are now complete, as (start, end) times.

    Windows are [end - size, end) with end = first + size, then every stride. The same grid as the file
    pipeline; `finish` adds the file pipeline's last window, aligned to the end of the video.
    """

    def __init__(self, size: float = 5.0, stride: float = 2.5, opening: tuple[float, ...] = ()) -> None:
        self.size, self.stride, self.opening = size, stride, tuple(sorted(o for o in opening if o < size))
        self.reset()

    def reset(self) -> None:
        self.first: float | None = None
        self.next_end: float | None = None
        self.last_end: float | None = None
        self._opened = 0

    def push(self, ts: float) -> list[tuple[float, float]]:
        if self.first is None:
            self.first, self.next_end = ts, ts + self.size
        out = []
        while self._opened < len(self.opening) and ts >= self.first + self.opening[self._opened] - 1e-6:
            out.append((self.first, self.first + self.opening[self._opened]))  # a short first look, from the start
            self._opened += 1
        while ts >= self.next_end - 1e-6:
            out.append((self.next_end - self.size, self.next_end))
            self.last_end = self.next_end
            self.next_end += self.stride
        if len(out) > 1:  # frames stopped for a while: only the newest window still matters
            out = out[-1:]
        return out

    def finish(self, end: float) -> list[tuple[float, float]]:
        """The window still owed when the input ends at `end`."""
        if self.first is None or (self.last_end is not None and end <= self.last_end + 1e-6):
            return []
        return [(max(self.first, end - self.size), end)]

"""Link a track that ends to a new track that starts close by soon after (the same person given a new ID).

DeepSORT often gives a person a new ID after a sudden posture change such as a fall (fall demo clip: ID 1 until frame 80,
ID 11 from frame 90). This does not change tracking or any score: it only lets an alert say "ID 1 (later ID 11)" so the
reader can follow the person in the video. Heuristic, so the alert labels it as such.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _span(boxes: list) -> tuple[int, int] | None:
    seen = [i for i, b in enumerate(boxes) if b is not None]
    return (seen[0], seen[-1]) if seen else None


def _centre_size(box: list) -> tuple[np.ndarray, float]:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2]), max(x2 - x1, y2 - y1, 1.0)


def successors(tracked: Mapping[str, Any], max_gap_s: float = 1.5, max_dist: float = 1.0) -> dict[str, str]:
    """{ended track id: track id that continues it}.

    B continues A if B first appears 0 to `max_gap_s` after A was last seen, its first box centre is within `max_dist` times
    A's last box size of A's last centre, and A and B never appear in the same frame. Each track continues at most one
    other track, and has at most one successor (the nearest candidate wins).
    """
    fps = float(tracked["fps"])
    spans = {str(t): (_span(b), b) for t, b in zip(tracked["track_ids"], tracked["boxes"])}
    spans = {t: (s, b) for t, (s, b) in spans.items() if s is not None}
    candidates = []
    for a, ((a0, a1), ab) in spans.items():
        ca, size = _centre_size(ab[a1])
        for b, ((b0, b1), bb) in spans.items():
            if a == b or not (0 < b0 - a1 <= max_gap_s * fps):
                continue
            d = float(np.linalg.norm(_centre_size(bb[b0])[0] - ca)) / size
            if d <= max_dist:
                candidates.append((d, a, b))
    out: dict[str, str] = {}
    used: set[str] = set()
    for _, a, b in sorted(candidates):
        if a not in out and b not in used:
            out[a] = b
            used.add(b)
    return out


def later_ids(track_id: Any, links: Mapping[str, str]) -> list[str]:
    """The chain of IDs that continue `track_id` (empty if none)."""
    chain, cur = [], str(track_id)
    while cur in links and links[cur] not in chain and len(chain) < 10:
        cur = links[cur]
        chain.append(cur)
    return chain

# Measured 20 Dec: on MEVA normal footage 49 links over 156 tracks, on the distress tuning clips 97 over 386. With no identity
# labels we cannot say how many are right, so the interface words them as "likely".

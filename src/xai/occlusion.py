"""Who made the violence score high? Hide people and score again.

Each followed person is hidden in turn, then the two whose hiding lowers the score most. The same sizes of box are
then hidden away from them: a model that reacts to any blur must not get anybody named. Nobody is named unless hiding
them lowers the score's log-odds by at least MARGIN more than hiding elsewhere (MARGIN was fixed on the validation
study, scripts/occlusion_study.py: it names somebody in about 1 flagged clip in 3, "could not tell" otherwise).

This shows what moves the model's score. It is not proof of who did anything.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

MARGIN = 1.0       # log-odds
SHARE = 0.8        # one person is named alone when hiding them does this much of what hiding both does
MAX_PEOPLE = 4     # the most present; each costs one scoring run
RANDOM_TRIES = 3

Boxes = dict[int, list[tuple[int, int, int, int]]]  # frame number -> areas to hide in it


def hide(frames: Sequence[np.ndarray], areas: Boxes) -> list[np.ndarray]:
    """The frames with each area blurred beyond recognition (only changed frames are copied)."""
    out = list(frames)
    for n, boxes in areas.items():
        img = frames[n].copy()
        for x1, y1, x2, y2 in boxes:
            part = img[y1:y2, x1:x2]
            if part.size:
                small = cv2.resize(part, (3, 3), interpolation=cv2.INTER_AREA)
                img[y1:y2, x1:x2] = cv2.resize(small, (part.shape[1], part.shape[0]), interpolation=cv2.INTER_LINEAR)
        out[n] = img
    return out


def join(*many: Boxes) -> Boxes:
    out: Boxes = {}
    for areas in many:
        for n, boxes in areas.items():
            out.setdefault(n, []).extend(boxes)
    return out


def elsewhere(areas: Boxes, shape: tuple[int, int], rng: np.random.Generator) -> Boxes:
    """Boxes of the same sizes, all displaced by one of 40 random offsets (wrapping at the edges, so their layout and
    movement are kept): the offset that overlaps the originals least."""
    height, width = shape
    offsets = [(int(rng.integers(width)), int(rng.integers(height))) for _ in range(40)]

    def moved(offset: tuple[int, int], x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
        w, h = x2 - x1, y2 - y1
        x, y = (x1 + offset[0]) % max(width - w + 1, 1), (y1 + offset[1]) % max(height - h + 1, 1)
        return x, y, x + w, y + h

    def covered(offset: tuple[int, int]) -> int:
        return sum(max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                   for boxes in areas.values() for a in (moved(offset, *o) for o in boxes) for b in boxes)

    best = min(offsets, key=covered)
    return {n: [moved(best, *b) for b in boxes] for n, boxes in areas.items()}


def log_odds(p: float) -> float:
    p = min(max(p, 1e-7), 1 - 1e-7)
    return float(np.log(p / (1 - p)))


def blame(frames: Sequence[np.ndarray], people: Mapping[str, Boxes], score: Callable[[list[np.ndarray]], float],
          seed: int = 42) -> dict[str, Any]:
    """Run the hiding test. `people`: track id -> where they are, only for the frames the scorer looks at.

    Returns the score, the score with the pair (or the one person) hidden, the random-area scores, the people tested,
    the named ids (empty: could not tell) and the areas that were hidden.
    """
    full = score(list(frames))
    people = dict(sorted(people.items(), key=lambda kv: -len(kv[1]))[:MAX_PEOPLE])
    result: dict[str, Any] = {"score": full, "named": [], "tested": list(people), "hidden_score": None,
                              "random_scores": [], "areas": {}}
    if not people:
        return result
    single = {t: score(hide(frames, areas)) for t, areas in people.items()}
    top = sorted(single, key=single.get)[:2]
    areas = join(*(people[t] for t in top))
    hidden = score(hide(frames, areas)) if len(top) > 1 else single[top[0]]
    rng = np.random.default_rng(seed)
    randoms = [score(hide(frames, elsewhere(areas, frames[0].shape[:2], rng))) for _ in range(RANDOM_TRIES)]
    drop = log_odds(full) - log_odds(hidden)
    by_chance = max(0.0, max(log_odds(full) - log_odds(r) for r in randoms))
    result.update(hidden_score=hidden, random_scores=randoms, areas=areas, single_scores=single)
    if drop - by_chance >= MARGIN:
        first_alone = log_odds(full) - log_odds(single[top[0]]) >= SHARE * drop
        result["named"] = top[:1] if first_alone else top
    return result

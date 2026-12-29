"""The hiding test on a made-up scorer that only sees two bright squares."""
from __future__ import annotations

import numpy as np

from src.xai.occlusion import blame, elsewhere, hide


def scene():
    frame = np.zeros((200, 300, 3), np.uint8)
    boxes = {"1": (20, 20, 60, 100), "2": (100, 20, 140, 100), "3": (220, 100, 260, 180)}
    for i, (x1, y1, x2, y2) in enumerate(boxes.values()):
        frame[y1 + 35:y2 - 35, x1 + 15:x2 - 15] = (255 if i < 2 else 90)  # small, so blurring the box mixes it away
    return [frame] * 4, {t: {n: [b] for n in range(4)} for t, b in boxes.items()}


def bright(x1, x2):
    """How much of the original brightness is left in one of the two squares that matter."""
    def score(frames):
        return float(frames[0][30:90, x1:x2].max()) / 255
    return score


def both(frames):
    left, right = bright(30, 50)(frames), bright(110, 130)(frames)
    return 0.999 if left > 0.9 and right > 0.9 else 0.5 if left > 0.9 or right > 0.9 else 0.02


def test_the_two_who_matter_are_named_and_the_bystander_is_not():
    frames, people = scene()
    result = blame(frames, people, both)
    assert sorted(result["named"]) == ["1", "2"]
    assert result["hidden_score"] == 0.02 and min(result["random_scores"]) > 0.9


def test_one_person_is_named_alone_when_hiding_them_is_enough():
    frames, people = scene()
    result = blame(frames, people, lambda f: 0.99 if bright(30, 50)(f) > 0.9 else 0.01)
    assert result["named"] == ["1"]


def test_nobody_is_named_when_hiding_people_changes_little():
    frames, people = scene()
    assert blame(frames, people, lambda f: 0.99)["named"] == []


def test_nobody_is_named_when_hiding_anything_lowers_the_score_as_much():
    frames, people = scene()
    clean = frames[0]
    result = blame(frames, people, lambda f: 0.99 if np.array_equal(f[0], clean) else 0.1)
    assert result["named"] == []


def test_no_people_means_nobody_named():
    frames, _ = scene()
    result = blame(frames, {}, both)
    assert result["named"] == [] and result["hidden_score"] is None


def test_hiding_copies_only_what_it_changes_and_random_areas_stay_inside():
    frames, people = scene()
    out = hide(frames, {1: people["1"][1]})
    assert out[0] is frames[0] and out[1] is not frames[1] and frames[1][60, 40, 0] == 255 and out[1][60, 40, 0] < 255
    moved = elsewhere(people["1"], (200, 300), np.random.default_rng(0))
    x1, y1, x2, y2 = moved[0][0]
    assert 0 <= x1 and x2 <= 300 and 0 <= y1 and y2 <= 200 and (x2 - x1, y2 - y1) == (40, 80)

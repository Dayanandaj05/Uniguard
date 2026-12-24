"""The quality gate and the confirmation over time, on made-up keypoints (tests only)."""
from __future__ import annotations

import numpy as np

from src.person.fall_quality import confirmed_over_time, usable

FPS = 10.0


def person(hip_y: list, lying: list, height: float = 200.0) -> np.ndarray:
    """A stick person per frame: upright with the head above the hips, or lying with it to the side."""
    out = np.zeros((len(hip_y), 17, 3))
    for f, (y, flat) in enumerate(zip(hip_y, lying)):
        along = np.linspace(-0.5, 0.5, 17) * height
        out[f, :, 0] = 300 + (along if flat else along * 0.05)
        out[f, :, 1] = y + (along * 0.05 if flat else along)
        out[f, :, 2] = 0.9
        out[f, [5, 6], :2] = (300 - 0.3 * height, y) if flat else (300, y - 0.3 * height)
        out[f, [11, 12], :2] = (300, y)
    return out


def test_a_fall_is_upright_then_a_drop_then_low() -> None:
    fall = person([300] * 10 + [350, 400] + [420] * 10, [False] * 11 + [True] * 11)
    assert confirmed_over_time(fall, FPS, 0.3)


def test_standing_lying_all_along_and_a_slow_sit_are_not_confirmed() -> None:
    assert not confirmed_over_time(person([300] * 20, [False] * 20), FPS, 0.3)
    assert not confirmed_over_time(person([420] * 20, [True] * 20), FPS, 0.3)
    slow = person(list(np.linspace(300, 370, 80)), [False] * 80)
    assert not confirmed_over_time(slow, FPS, 0.3)


def test_small_hidden_or_brief_people_are_unknown() -> None:
    good = person([300] * 20, [False] * 20)
    assert usable(good, 0.3)
    assert not usable(person([300] * 20, [False] * 20, height=40), 0.3)
    brief = good.copy()
    brief[5:, :, 2] = 0
    assert not usable(brief, 0.3)
    hidden = good.copy()
    hidden[:, :10, 2] = 0
    assert not usable(hidden, 0.3)


def test_a_person_lying_down_is_not_too_small() -> None:
    track = np.zeros((20, 17, 3))
    track[..., 0] = np.linspace(100, 300, 17)  # 200 px long
    track[..., 1] = np.linspace(400, 430, 17)  # 30 px high
    track[..., 2] = 0.9
    assert usable(track, 0.3)

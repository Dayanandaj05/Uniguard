"""Several people who suddenly start to run, and the ordinary scenes that must stay silent."""
from __future__ import annotations

from src.person.crowd import CrowdSettings, SuddenRunning


def play(speed, people=5, seconds=14.0, cfg=None):
    """`speed(person, t)` in body heights a second; everybody is 50 px tall."""
    crowd, x, found = SuddenRunning(cfg), [0.0] * people, []
    for i in range(int(seconds * 10)):
        t = i / 10
        for p in range(people):
            x[p] += speed(p, t) * 50 / 10
        got = crowd.step(t, {str(p): ([x[p], 100 * p, x[p] + 20, 100 * p + 50], None) for p in range(people)})
        if got:
            found.append((t, got))
    return found


def test_people_who_break_into_a_run_are_reported_soon_after():
    found = play(lambda p, t: 0.7 if t < 8 else 2.5)
    assert found and 8.5 < found[0][0] < 10.5
    assert "5 of 5 people suddenly started to run" == found[0][1]["reason"]


def test_walking_one_runner_and_joggers_who_ran_all_along_stay_silent():
    assert not play(lambda p, t: 0.9)
    assert not play(lambda p, t: 3.0 if p == 0 and t > 8 else 0.5)
    assert not play(lambda p, t: 2.5)


def test_it_can_be_switched_off():
    assert not play(lambda p, t: 0.7 if t < 8 else 2.5, cfg=CrowdSettings(on=False))

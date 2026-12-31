"""Distress signs on made-up body points: what must count, what must not, and what happens when points are hidden."""
from __future__ import annotations

import numpy as np

from src.person.signs import DistressMonitor, Settings, Lifts

SHAPE, FPS = (480, 640), 10


def body(x: float = 300, y: float = 200, wrists=((-25, 60), (25, 60)), conf: float = 0.9):
    """A standing person, torso 60 px. Wrists are given relative to the middle of the shoulders."""
    k = np.zeros((17, 3))
    k[:, 2] = conf
    k[0, :2] = x, y - 25
    k[1:5, :2] = x, y - 28
    k[5, :2], k[6, :2] = (x + 18, y), (x - 18, y)
    k[7, :2], k[8, :2] = (x + 22, y + 30), (x - 22, y + 30)
    k[9, :2], k[10, :2] = (x + wrists[1][0], y + wrists[1][1]), (x + wrists[0][0], y + wrists[0][1])
    k[11, :2], k[12, :2] = (x + 12, y + 60), (x - 12, y + 60)
    k[13, :2], k[14, :2] = (x + 12, y + 95), (x - 12, y + 95)
    k[15, :2], k[16, :2] = (x + 12, y + 130), (x - 12, y + 130)
    return np.array([x - 40, y - 40, x + 40, y + 140.0]), k


def lying(x: float = 300, y: float = 300):
    """The same person turned on their side."""
    _, k = body(0, 0)
    turned = k.copy()
    turned[:, 0], turned[:, 1] = x + k[:, 1], y + k[:, 0]
    return np.array([x - 40, y - 40, x + 140, y + 40.0]), turned


def play(seconds, person, cfg=None, motion=0.2, monitor=None, start=0.0, tid="1"):
    m = monitor or DistressMonitor(cfg or Settings())
    for i in range(int(seconds * FPS)):
        t = start + i / FPS
        got = person(t)
        people = {} if got is None else {tid: got}
        m.step(t, people, SHAPE, motion={tid: motion})
    return m


def wave(t):
    return body(wrists=((-25, 60), (50 + 25 * np.sin(2 * np.pi * t), -35)))


def test_waving_counts_only_after_its_time():
    assert not play(1.0, wave).report()
    found = play(4.0, wave).report()
    assert found and found[0]["sign"] == "help" and "waving" in found[0]["reason"]


def test_one_weak_sign_is_only_watch_and_a_lasting_one_alerts():
    assert play(3.0, wave).report()[0]["level"] == "Watch"
    assert play(7.0, wave).report()[0]["level"] == "Potential"


def test_a_short_greeting_does_not_count():
    assert not play(6.0, lambda t: wave(t) if t < 1.2 else body()).report()


def test_a_hand_held_still_at_the_ear_is_not_a_call_for_help():
    signs = [s for r in play(8.0, lambda t: body(wrists=((-25, 60), (14, -22)))).report() for s in r["signs"]]
    assert "help" not in signs


def test_both_hands_held_up_count_without_waving():
    found = play(4.0, lambda t: body(wrists=((-30, -60), (30, -60)))).report()
    assert found and found[0]["signs"]["help"]["how"] == "both hands held up"


def test_lying_still_counts_and_lying_while_moving_does_not():
    still = play(15.0, lambda t: lying(), motion=0.0).report()
    assert still and still[0]["sign"] == "down" and still[0]["level"] == "Potential"
    assert not any("down" in r["signs"] for r in play(15.0, lambda t: lying(), motion=0.3).report())


def test_lying_in_a_rest_area_is_expected():
    m = DistressMonitor(Settings(), rest_areas=[[[0, 0], [1, 0], [1, 1], [0, 1]]])
    assert not any("down" in r["signs"] for r in play(15.0, lambda t: lying(), motion=0.0, monitor=m).report())


def test_a_new_tracker_number_does_not_restart_the_clock():
    m = play(7.0, lambda t: lying(), motion=0.0)
    m = play(7.0, lambda t: lying(), motion=0.0, monitor=m, start=7.0, tid="9")
    found = m.report()
    assert len(found) == 1 and found[0]["ids"] == ["1", "9"] and found[0]["signs"]["down"]["seconds"] > 10


def test_hidden_points_are_unknown_not_a_sign():
    assert not play(12.0, lambda t: body(conf=0.1)).report()


def test_a_sign_that_is_switched_off_stays_silent():
    assert not play(7.0, wave, Settings(on={"help": False, "down": True, "protective": False})).report()


def test_ordinary_standing_gives_nothing():
    assert not play(20.0, lambda t: body(x=100 + 10 * t)).report()


def crouched(wrists):
    box, k = body(wrists=wrists)
    k[13:15, 1] -= 30
    k[15:17, 1] -= 105  # ankles almost at hip height
    return box, k


def test_both_hands_over_the_face_are_a_protective_posture():
    found = play(7.0, lambda t: body(wrists=((-8, -20), (8, -20)))).report()
    assert found and "protective" in found[0]["signs"]


def test_crouching_alone_is_no_sign_but_with_a_hand_at_the_head_it_is():
    assert not play(20.0, lambda t: crouched(((-25, 60), (25, 60)))).report()
    assert "protective" in play(7.0, lambda t: crouched(((-25, 60), (8, -20)))).report()[0]["signs"]


def test_arms_of_somebody_lying_are_not_a_call_for_help():
    def person(t):
        box, k = lying()
        k[9, :2] = 300 + 30 * np.sin(2 * np.pi * t), 230
        return box, k
    assert not any("help" in r["signs"] for r in play(8.0, person, motion=0.3).report())


def test_camera_settings_reach_the_monitor_and_bad_times_are_refused():
    import pytest

    from src.person.signs import for_camera
    from src.rules.zones import validate

    rules = validate({"zones": [{"name": "bed", "polygon": [[0, 0], [1, 0], [1, 1]], "rest": True}],
                      "signs": {"help": {"on": False}, "down": {"on": True, "seconds": 20}}})
    m = for_camera(rules)
    assert m.cfg.on == {"help": False, "down": True, "protective": True}
    assert m.cfg.hold_s["down"] == 20 and len(m.rest_areas) == 1
    with pytest.raises(ValueError):
        validate({"signs": {"down": {"on": True, "seconds": 1}}})
    with pytest.raises(ValueError):
        validate({"signs": {"emotion": {"on": True}}})


def test_a_sign_that_ended_between_two_windows_is_still_reported_once():
    m = play(6.0, lambda t: wave(t) if t < 3.5 else body())
    assert not m.report()
    assert m.take() and not m.take()


def test_people_with_hidden_points_are_listed_as_unknown():
    assert play(4.0, lambda t: body(conf=0.1)).unknown() == ["1"]
    assert not play(4.0, lambda t: body()).unknown()


def test_a_twitch_does_not_restart_the_clock_of_somebody_lying_but_getting_up_does():
    m = DistressMonitor(Settings())
    for i in range(300):
        t = i / FPS
        m.step(t, {"1": lying()}, SHAPE, motion={"1": 0.4 if 8.0 < t < 9.2 else 0.0})
    assert m.report()[0]["signs"]["down"]["seconds"] > 25
    play(4.0, lambda t: body(), monitor=m, start=30.0)
    assert not any("down" in r["signs"] for r in m.report())


def test_somebody_lying_whom_the_detector_loses_still_counts_while_the_picture_stays_the_same():
    rng = np.random.default_rng(0)
    floor = rng.integers(90, 96, (*SHAPE, 3), np.uint8)
    floor[270:330, 260:440] = 200
    m = DistressMonitor(Settings())
    for i in range(200):
        m.step(i / FPS, {"1": lying()} if i < 60 else {}, SHAPE, frame=floor)
    assert m.report() and m.report()[0]["signs"]["down"]["seconds"] > 15
    empty = rng.integers(90, 96, (*SHAPE, 3), np.uint8)
    for i in range(200, 280):  # the person has gone
        m.step(i / FPS, {}, SHAPE, frame=empty)
    assert not m.report()


def test_arms_raised_and_lowered_again_and_again_are_a_call_for_help_but_reaching_once_is_not():
    def signal(t):
        y = 25 - 65 * np.sin(2 * np.pi * t / 1.6)
        return body(wrists=((-50, y), (50, y)))

    found = play(7.0, signal).report()
    assert found and found[0]["signs"]["help"]["how"].startswith("arms raised and lowered")
    assert not play(8.0, lambda t: signal(t) if t < 1.6 else body()).report()
    one = lambda t: body(wrists=((-50, 90), (50, 25 - 65 * np.sin(2 * np.pi * t / 1.6))))
    assert "raised and lowered" not in str(play(7.0, one).report())  # one arm swinging is no signal


def test_a_wave_first_seen_at_middle_height_is_counted() -> None:
    cfg, arm = Settings(), Lifts()
    for i in range(80):  # starts half way, swings less than a whole lift to either side of that place
        arm.update(i / 10, (0.0, 0.6 * cfg.lift * np.sin(2 * np.pi * i / 16), 1.0), True, cfg)
    assert arm.count >= cfg.lifts


# ---- look-alikes: ordinary things that must not raise a distress sign ----
def signs_after(seconds, person, **more):
    return sorted({s for r in play(seconds, person, **more).report() for s in r["signs"]})


def test_a_phone_call_is_no_sign():
    assert signs_after(30.0, lambda t: body(wrists=((-25, 60), (14, -26)))) == []


def test_scratching_the_head_with_one_hand_is_no_sign():
    assert signs_after(8.0, lambda t: body(wrists=((-25, 60), (10 + 4 * np.sin(2 * np.pi * 3 * t), -34)))) == []


def test_tying_shoes_is_no_sign():
    assert signs_after(20.0, lambda t: crouched(((-10, 100), (10, 100)))) == []


def test_sitting_with_hands_in_the_lap_is_no_sign():
    def sitting(t):
        box, k = body(wrists=((-10, 55), (10, 55)))
        k[13:15, 1] -= 30
        k[15:17, 1] -= 30
        return box, k
    assert signs_after(30.0, sitting) == []


def test_stretching_both_arms_up_once_is_no_sign():
    up = lambda t: body(wrists=((-30, -60), (30, -60))) if 2 < t < 3.5 else body()
    assert signs_after(10.0, up) == []


def test_a_mask_or_scarf_that_hides_the_nose_is_no_sign():
    def masked(t):
        box, k = body()
        k[0, 2] = 0.05
        return box, k
    assert signs_after(30.0, masked) == []


def test_known_false_alarm_jumping_jacks_read_as_calling_for_help() -> None:
    """Exercise is a look-alike the rule cannot tell apart: both arms go up and down again and again, which is
    exactly the distress signal. Recorded so that it is not forgotten; see SHOW.md, known limits."""
    def jacks(t):
        y = 25 - 65 * np.sin(2 * np.pi * t / 1.2)
        return body(wrists=((-50, y), (50, y)))
    assert signs_after(8.0, jacks) == ["help"]


def test_two_weak_signs_together_raise_the_level() -> None:
    def both(t):  # crouched with a hand at the head; the other hand starts waving after 3 seconds
        other = (50 + 25 * np.sin(2 * np.pi * t), -35) if t >= 3 else (25, 60)
        return crouched((other, (8, -20)))

    assert play(3.0, both).report() == []
    found = play(6.5, both).report()
    assert set(found[0]["signs"]) == {"help", "protective"}
    assert all(s["points"] == 1 for s in found[0]["signs"].values()) and found[0]["level"] == "Potential"

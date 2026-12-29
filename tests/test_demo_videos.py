"""The demo that stays on one test: switching, videos added while it runs, and zones drawn on them."""
from __future__ import annotations

import io
from pathlib import Path

import pytest

from src.live import demo_videos
from src.live.sources import make_source
from tests.test_playlist import clip, playlist


def staying(tmp_path: Path, items: list[dict]):
    import json

    path = Path(playlist(tmp_path, items).removeprefix("demo:"))
    path.write_text(json.dumps(json.loads(path.read_text()) | {"stay": True}))
    return make_source(f"demo:{path}", loop=True, speed=0)


def two(tmp_path: Path):
    for name in ("a.mp4", "b.mp4"):
        clip(tmp_path / name, 5)
    return staying(tmp_path, [{"file": "a.mp4", "title": "one", "short": "A"}, {"file": "b.mp4", "title": "two", "short": "B"}])


def test_a_test_repeats_until_another_is_chosen(tmp_path: Path) -> None:
    source = two(tmp_path)
    source.open()
    for _ in range(12):
        source.read()
    assert source.playing == 0
    source.jump(1)
    for _ in range(12):
        source.read()
    assert source.playing == 1


def test_an_added_video_plays_and_is_not_a_test(tmp_path: Path) -> None:
    source = two(tmp_path)
    source.open()
    clip(tmp_path / "c.mp4", 5)
    number = source.add(tmp_path / "c.mp4", "mine.mp4", demo_videos.with_zone(demo_videos.rules_for("x"), None))
    source.jump(number)
    _, ts = source.read()
    assert source.playing == 2 and source.scenes() == ["A", "B"] and source.added() == [{"index": 2, "name": "mine.mp4"}]
    assert source.begun(ts) == ts


def test_an_upload_is_checked_and_short_ones_are_repeated(tmp_path: Path) -> None:
    clip(tmp_path / "a.mp4", 80)
    video = demo_videos.save("../../My fight.MP4", io.BytesIO((tmp_path / "a.mp4").read_bytes()), tmp_path / "up")
    assert video.name == "My fight.MP4" and video.path.parent == tmp_path / "up"
    assert video.repeat * video.seconds >= demo_videos.SHORT_S
    for name, data in (("a.txt", b"x"), ("a.mp4", b"not a video"), ("a.mp4", b"")):
        with pytest.raises(demo_videos.Refused):
            demo_videos.save(name, io.BytesIO(data), tmp_path / "up")
    assert len(list((tmp_path / "up").iterdir())) == 1  # refused files are not left behind


def test_a_drawn_zone_is_kept_for_the_same_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo_videos, "ZONES", tmp_path / "zones.json")
    rules = demo_videos.with_zone(demo_videos.rules_for("k"), [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]])
    demo_videos.remember("k", rules)
    again = demo_videos.rules_for("k")
    assert again.zones[0].entry and again.zones[0].polygon == rules.zones[0].polygon and not demo_videos.rules_for("other").zones
    assert not demo_videos.with_zone(again, None).zones
    with pytest.raises(ValueError):
        demo_videos.with_zone(again, [[0, 0], [2, 2], [1, 1]])


def test_switching_shows_nothing_of_the_test_before(tmp_path: Path) -> None:
    from src.live.engine import Engine
    from src.live.store import IncidentStore
    from tests.test_live import Models, config

    store = IncidentStore(tmp_path / "s")
    engine = Engine(two(tmp_path), config(tmp_path), Models(), store)
    row = store.add(camera="c", module="Violence", category="violence", level="Critical", started="x", evidence={}, status="open")
    assert [r["id"] for r in engine.detected()] == [row]
    engine.jump(1)
    assert engine.detected() == []
    skip = engine._skip_before
    with pytest.raises(ValueError):
        engine.jump(9)
    assert engine._skip_before == skip


def test_a_leftover_picture_does_not_pass_its_zone_to_the_next_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.live.engine import Engine
    from src.live.store import IncidentStore
    from tests.test_live import Models, config

    monkeypatch.setattr("src.live.engine.step_tracker", lambda *_: ({}, set()))
    source = two(tmp_path)
    source.items[0]["camera_rules"] = demo_videos.with_zone(source.items[0]["camera_rules"], [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]])
    engine = Engine(source, config(tmp_path), Models(), IncidentStore(tmp_path / "s"))
    source.open()
    old = source.read()
    engine.jump(1)
    new = source.read()
    engine._after_gap()  # the switch is known before the last old picture has been tracked
    for picture, ts in (old, new):
        engine.to_track.put((ts, picture))
        engine._track()
    assert not engine.rules.rules.zones

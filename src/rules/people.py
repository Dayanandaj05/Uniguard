"""Zone entry, loitering and presence outside hours, from tracked boxes.

A tracker loses people and gives them new IDs, so state belongs to a "visitor", not to a track ID: a new ID that
appears where a visitor was last seen, soon after, is that visitor again. Where somebody stands is the bottom
middle of their box (their feet), which is what a floor zone means.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Mapping

from src.rules.zones import CameraRules, Zone, allowed_now, inside


@dataclass(frozen=True)
class Event:
    """Something a rule found. `kind` is entry, loitering or after_hours (or left / removed for objects)."""

    kind: str
    zone: str
    person: str  # visitor's current track ID, or "" for an object
    t: float  # stream seconds
    reason: str
    box: tuple[float, float, float, float]


@dataclass
class _Stay:
    """One visitor's relation to one zone."""

    since: float | None = None  # when they came in (None: not in)
    last_in: float = 0.0
    seen_out: bool = False  # were they ever seen outside this zone?
    entered: bool = False  # entry already reported for this visit
    loitered: bool = False
    after_hours: bool = False


@dataclass
class _Visitor:
    track: str
    first: float
    last: float
    box: tuple[float, float, float, float]
    frames: int = 0
    stays: dict[str, _Stay] = field(default_factory=dict)


class PeopleRules:
    """Feed every processed frame; get the events that became true on it."""

    def __init__(self, rules: CameraRules, confirm_s: float = 0.2, gap_s: float = 3.0, relink_s: float = 4.0,
                 relink_dist: float = 1.2) -> None:
        self.rules = rules
        self.confirm_s = confirm_s  # inside (or present) this long before anything is said: cuts flicker
        self.gap_s = gap_s  # outside or unseen this long ends a visit to a zone
        self.relink_s, self.relink_dist = relink_s, relink_dist
        self.visitors: dict[str, _Visitor] = {}  # by current track ID

    def _adopt(self, track: str, box: tuple, t: float, present: set[str]) -> _Visitor:
        """The visitor behind a track ID never seen before: a lost one close by, or a new one."""
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_d = None, self.relink_dist
        for old, v in self.visitors.items():
            if old in present or not 0 <= t - v.last <= self.relink_s:
                continue
            ox, oy = (v.box[0] + v.box[2]) / 2, (v.box[1] + v.box[3]) / 2
            size = max(v.box[2] - v.box[0], v.box[3] - v.box[1], 1.0)
            d = ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5 / size
            if d < best_d:
                best, best_d = old, d
        if best is None:
            return _Visitor(track, t, t, box)
        visitor = self.visitors.pop(best)
        visitor.track = track
        return visitor

    def step(self, t: float, people: Mapping[str, tuple], shape: tuple[int, int],
             clock: dt.datetime | None = None) -> list[Event]:
        """`people`: track ID to box [x1, y1, x2, y2] in pixels of a picture of `shape` (height, width)."""
        h, w = shape
        present = set(people)
        ignore = [z for z in self.rules.zones if z.ignore]
        events: list[Event] = []
        for track, raw in people.items():
            box = tuple(float(v) for v in raw)
            v = self.visitors.get(track) or self._adopt(track, box, t, present)
            self.visitors[track] = v
            v.last, v.box, v.frames = t, box, v.frames + 1
            feet = ((box[0] + box[2]) / 2 / w, box[3] / h)
            expected = any(inside(feet, z.polygon) for z in ignore)
            for zone in self.rules.zones:
                if not zone.ignore:
                    events += self._zone(v, zone, inside(feet, zone.polygon), expected, t, clock)
        for track, v in list(self.visitors.items()):
            if t - v.last > max(self.relink_s, self.gap_s):
                del self.visitors[track]
        return events

    def _zone(self, v: _Visitor, zone: Zone, within: bool, expected: bool, t: float,
              clock: dt.datetime | None) -> list[Event]:
        stay = v.stays.setdefault(zone.name, _Stay())
        if stay.since is not None and t - stay.last_in > self.gap_s:
            stay.since, stay.entered, stay.loitered, stay.after_hours = None, False, False, False
        if not within:
            stay.seen_out = True
            return []
        if stay.since is None:
            stay.since = t
        stay.last_in = t
        here = t - stay.since
        if here < self.confirm_s:
            return []
        out = []
        make = lambda kind, reason: out.append(Event(kind, zone.name, v.track, t, reason, v.box))
        if zone.entry and not stay.entered:
            stay.entered = True
            make("entry", f"ID {v.track} came into the zone '{zone.name}'")
        if zone.loiter_s is not None and not expected and not stay.loitered and here >= zone.loiter_s:
            stay.loitered = True
            make("loitering", f"ID {v.track} has been in the zone '{zone.name}' for {here:.0f} s (limit {zone.loiter_s:.0f} s)")
        if zone.hours and clock is not None and not stay.after_hours and not allowed_now(zone.hours, clock):
            stay.after_hours = True
            spans = ", ".join(f"{a} to {b}" for a, b in zone.hours)
            make("after_hours", f"ID {v.track} is in the zone '{zone.name}' at {clock:%H:%M}; allowed {spans}")
        return out

"""Distress signs other than falls, followed over time for each person (docs/build/DISTRESS_SPRINT.md).

Three signs, each a plain rule on the tracker's body points and on movement inside the person's box:

    help        a hand held above the shoulder and moving to and fro, or both hands held up
    down        lying (torso near level, legs not underneath) and hardly moving
    protective  curled up or crouched, or a hand held at the face

A sign has a time it must last before it counts, and an on/off switch. Time is carried across windows, and across a new
tracker number when the new person stands where the old one was. Body points that are hidden give "unknown", never "safe":
an unknown moment neither counts for a sign nor ends it, up to a short limit.

Points add up per person (`Settings.points`): one weak sign is only "Watch"; two together, or one that lasts, alert.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

import numpy as np

from src.person.stillness import PictureMemory, changed_share, small_gray

SIGNS = ("help", "down", "protective")
NAMES = {"help": "Calling for help", "down": "Person down, not moving", "protective": "Protective posture"}
JOINTS = {"help": (5, 6, 7, 8, 9, 10), "down": (5, 6, 11, 12, 13, 14), "protective": (0, 9, 10, 11, 12, 13, 14)}
LEVELS = {0: "Normal", 1: "Watch", 2: "Potential", 3: "Critical"}
NOSE, SHOULDERS, ELBOWS, WRISTS, HIPS, KNEES, ANKLES = 0, (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)


@dataclass(frozen=True)
class Settings:
    """Thresholds (chosen on tuning clips only) and the operator's switches and times."""

    on: Mapping[str, bool] = field(default_factory=lambda: {"help": True, "down": True, "protective": True})
    hold_s: Mapping[str, float] = field(default_factory=lambda: {"help": 2.0, "down": 10.0, "protective": 5.0})
    conf: float = 0.30
    # help
    raised: float = 0.0  # wrist this many torso lengths above the shoulder
    sweep: float = 0.8  # torso lengths a second the hand travels sideways to count as waving
    turns: int = 2  # changes of direction inside `hold_s`
    # down
    level_deg: float = 50.0  # torso further than this from upright
    legs_under: float = 0.9  # ankles this many torso lengths below the hips: standing and bending, not lying
    wide: float = 1.25  # box width over height, used only when the torso is hidden
    still: float = 0.03  # share of the box that changes; below this nobody is moving
    # protective
    face: float = 0.60  # wrist to nose, in shoulder widths
    crouch: float = 1.1  # ankle height under the hip, in torso lengths
    # a sign survives this long without being confirmed (hidden points, a lost box)
    gap_s: float = 1.0
    down_gap_s: float = 5.0

    def level(self, points: int) -> str:
        return LEVELS[min(points, 3)]

    def points(self, sign: str, seconds: float) -> int:
        """What one sign is worth after `seconds`: weak at its set time, more when it lasts."""
        hold = self.hold_s[sign]
        if seconds < hold:
            return 0
        if sign == "down":  # serious by itself
            return 3 if seconds >= 3 * hold else 2
        return 2 if seconds >= 2 * hold + (5.0 if sign == "protective" else 0.0) else 1


def _middle(k: np.ndarray, pair: tuple[int, int], conf: float) -> np.ndarray | None:
    seen = [k[j, :2] for j in pair if k[j, 2] >= conf]
    return np.mean(seen, axis=0) if seen else None


def frame_facts(k: np.ndarray, box: "np.ndarray | list[float]", cfg: Settings) -> dict[str, Any]:
    """What one frame shows. None means the points needed are hidden."""
    k = np.asarray(k, dtype=np.float64)
    shoulder, hip = _middle(k, SHOULDERS, cfg.conf), _middle(k, HIPS, cfg.conf)
    ankle, knee = _middle(k, ANKLES, cfg.conf), _middle(k, KNEES, cfg.conf)
    width, height = float(box[2] - box[0]), float(box[3] - box[1])
    torso = None if shoulder is None or hip is None else float(np.linalg.norm(shoulder - hip))
    size = max(torso or 0.0, 0.2 * max(width, height), 1.0)  # a torso seen end-on looks short; the box sets a floor
    facts: dict[str, Any] = {"size": size, "hands": [None, None], "up": [None, None]}
    for side in (0, 1):  # each hand against its own shoulder, or the middle when that one is hidden
        s, w = k[SHOULDERS[side]], k[WRISTS[side]]
        base = s[:2] if s[2] >= cfg.conf else shoulder
        if w[2] >= cfg.conf and base is not None:
            facts["hands"][side] = ((w[0] - base[0]) / size, (base[1] - w[1]) / size)
            facts["up"][side] = facts["hands"][side][1] > cfg.raised
    nose = k[NOSE, :2] if k[NOSE, 2] >= cfg.conf else None
    facts["both_up"] = None if nose is None or min(k[9, 2], k[10, 2]) < cfg.conf else bool(max(k[9, 1], k[10, 1]) < nose[1])
    tilt = None if torso is None or torso < 0.08 * max(width, height) else \
        float(np.degrees(np.arctan2(abs(shoulder[0] - hip[0]), hip[1] - shoulder[1])))
    legs = None if hip is None or (ankle is None and knee is None) else \
        float((ankle if ankle is not None else hip + 2 * (knee - hip))[1] - hip[1]) / size
    if tilt is not None:
        facts["lying"] = tilt > cfg.level_deg and not (legs is not None and legs > cfg.legs_under)
    else:
        facts["lying"] = True if height > 0 and width / height > cfg.wide else None
    facts["crouched"] = None if tilt is None or legs is None else bool(tilt <= cfg.level_deg and legs < cfg.crouch)
    a, b = k[5], k[6]
    apart = float(np.linalg.norm(a[:2] - b[:2])) if min(a[2], b[2]) >= cfg.conf else 0.0
    apart = max(apart, 0.45 * size)  # seen from the side the shoulders nearly coincide
    near = [float(np.linalg.norm(k[w, :2] - nose)) / apart for w in WRISTS if k[w, 2] >= cfg.conf] if nose is not None else []
    facts["at_face"] = min(near) < cfg.face if near else None
    return facts


@dataclass
class Timer:
    """How long something has held; short gaps are bridged."""

    gap_s: float
    since: float | None = None
    last: float | None = None

    def update(self, t: float, state: "bool | None") -> float:
        """Seconds so far. `None` (unknown) keeps the time but adds none after `gap_s`."""
        if state:
            if self.since is None:
                self.since = t
            self.last = t
        elif self.since is not None and t - self.last > (self.gap_s if state is None else min(self.gap_s, 0.5)):
            self.since = self.last = None
        return 0.0 if self.since is None else self.last - self.since


@dataclass
class Person:
    """One person's recent past. `ids` grows when the tracker renames them."""

    ids: list[str]
    box: np.ndarray
    seen: float
    hands: deque = field(default_factory=deque)  # (t, facts["hands"], facts["up"])
    motion: deque = field(default_factory=deque)  # (t, share of the box that changed)
    timers: dict[str, Timer] = field(default_factory=dict)
    spot: "np.ndarray | None" = None  # small grey picture when last seen lying
    status: dict[str, dict[str, Any]] = field(default_factory=dict)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared area over the smaller box: a person who curls up stays 'the same place'."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return float(w * h / max(min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])), 1e-6))


def waving(hands: deque, side: int, since: float, cfg: Settings) -> tuple[bool | None, float, int]:
    """(is this hand up and moving to and fro, sideways speed in torso lengths a second, turns) since `since`."""
    rows = [(t, h[side], u[side]) for t, h, u in hands if t >= since - 1e-6]
    seen = [(t, h[0]) for t, h, u in rows if h is not None and u]
    known = sum(h is not None for _, h, _ in rows)
    if not rows or known < 0.4 * len(rows):
        return None, 0.0, 0
    if len(seen) < 0.6 * known or len(seen) < 4:
        return False, 0.0, 0
    t, x = np.array(seen).T
    x = np.convolve(np.pad(x, 1, mode="edge"), np.ones(3) / 3, "valid")  # one noisy frame is not a movement
    speed = float(np.abs(np.diff(x)).sum() / max(t[-1] - t[0], 1e-6))
    # turning points: the hand must come back by at least a fifth of a torso length
    turns, extreme, way = 0, x[0], 0
    for v in x[1:]:
        if way >= 0 and v > extreme or way <= 0 and v < extreme:
            way = way or (1 if v > extreme else -1)
            extreme = v
        elif way and abs(v - extreme) >= 0.2:
            turns, way, extreme = turns + 1, -way, v
    return speed >= cfg.sweep and turns >= cfg.turns, speed, turns


class DistressMonitor:
    """Feed it every tracked frame; `report` says how each person looks now."""

    def __init__(self, cfg: Settings | None = None, rest_areas: "list[list[list[float]]] | None" = None) -> None:
        self.cfg = cfg or Settings()
        self.rest_areas = rest_areas or []  # polygons in fractions of the picture where lying is expected
        self.people: list[Person] = []
        self.memory = PictureMemory()

    def _who(self, tid: str, t: float, box: np.ndarray, taken: set[int]) -> Person:
        for p in self.people:
            if tid in p.ids:
                return p
        lost = [p for p in self.people if id(p) not in taken and p.seen < t and t - p.seen <= self._patience(p)
                and overlap(p.box, box) >= 0.5]
        if lost:
            best = max(lost, key=lambda p: overlap(p.box, box))
            best.ids.append(tid)
            return best
        new = Person([tid], box, t, timers={"wave_l": Timer(self.cfg.gap_s), "wave_r": Timer(self.cfg.gap_s),
                                            "both_up": Timer(self.cfg.gap_s), "down": Timer(self.cfg.down_gap_s),
                                            "crouched": Timer(self.cfg.gap_s), "at_face": Timer(self.cfg.gap_s)})
        self.people.append(new)
        return new

    def _patience(self, p: Person) -> float:
        return 60.0 if p.timers["down"].since is not None else 2.0

    def _resting(self, box: np.ndarray, shape: tuple[int, int]) -> bool:
        from src.rules.zones import inside

        middle = ((box[0] + box[2]) / 2 / shape[1], (box[1] + box[3]) / 2 / shape[0])
        return any(inside(middle, area) for area in self.rest_areas)

    def step(self, t: float, people: Mapping[str, tuple[Any, np.ndarray]], shape: tuple[int, int],
             frame: "np.ndarray | None" = None, motion: "Mapping[str, float] | None" = None) -> None:
        """One frame: `people` maps track id to (box, body points). Give the picture, or movement measured before."""
        pair = None if frame is None else self.memory.add(t, frame)
        taken: set[int] = set()
        renamed = [p for p in self.people if any(i in people for i in p.ids)]
        taken |= {id(p) for p in renamed}
        for tid, (box, k) in people.items():
            box = np.asarray(box, dtype=np.float64)
            p = self._who(tid, t, box, taken)
            taken.add(id(p))
            p.box, p.seen = box, t
            f = frame_facts(k, box, self.cfg)
            p.hands.append((t, f["hands"], f["up"]))
            while p.hands[0][0] < t - max(self.cfg.hold_s["help"], 2.0) - 0.1:
                p.hands.popleft()
            moved = (motion or {}).get(tid) if pair is None else changed_share(pair[0], pair[1], box, pair[2])
            if moved is not None:
                p.motion.append((t, moved))
            while p.motion and p.motion[0][0] < t - 2.0:
                p.motion.popleft()
            self._signs(p, t, f, shape)
            if frame is not None and p.timers["down"].since is not None:
                p.spot = pair[0] if pair is not None else small_gray(frame)
        for p in self.people:  # somebody lying is often no longer found: is the picture there still the same?
            if p.seen < t and p.timers["down"].since is not None and p.spot is not None and pair is not None:
                share = changed_share(pair[0], p.spot, p.box, pair[2])
                here = None if share is None else share < 0.15
                self._status_down(p, t, here if here else None)
        self.people = [p for p in self.people if t - p.seen <= self._patience(p)]

    def _signs(self, p: Person, t: float, f: Mapping[str, Any], shape: tuple[int, int]) -> None:
        cfg, status = self.cfg, p.status
        window = min(cfg.hold_s["help"], 2.0)  # to-and-fro is judged over two seconds, then has to go on
        best = 0.0
        for side, key in enumerate(("wave_l", "wave_r")):
            long_enough = p.hands[-1][0] - p.hands[0][0] >= 0.8 * window
            yes, _, _ = waving(p.hands, side, t - window, cfg) if long_enough else (None, 0, 0)
            held = p.timers[key].update(t, yes)
            best = max(best, held + window if p.timers[key].since is not None else 0.0)
        both = p.timers["both_up"].update(t, f["both_up"])
        status["help"] = {"seconds": max(best, both), "how": "both hands held up" if both >= best else "one hand raised and waving"}
        quiet = None if not p.motion else float(np.median([m for _, m in p.motion])) < cfg.still
        lying = f["lying"] if not self._resting(p.box, shape) else False
        self._status_down(p, t, False if lying is False else None if lying is None or quiet is None else quiet)
        crouched, face = p.timers["crouched"].update(t, f["crouched"]), p.timers["at_face"].update(t, f["at_face"])
        status["protective"] = {"seconds": max(crouched, face),
                                "how": "crouched or curled up" if crouched >= face else "a hand held at the face"}

    def _status_down(self, p: Person, t: float, state: "bool | None") -> None:
        p.status["down"] = {"seconds": p.timers["down"].update(t, state), "how": "lying and hardly moving"}

    def report(self) -> list[dict[str, Any]]:
        """Everybody with at least one sign that has lasted long enough, worst first."""
        out = []
        for p in self.people:
            signs = {}
            for name, s in p.status.items():
                points = self.cfg.points(name, s["seconds"]) if self.cfg.on.get(name) else 0
                if points:
                    signs[name] = dict(s, points=points)
            if not signs:
                continue
            total = sum(s["points"] for s in signs.values())
            main = max(signs, key=lambda n: (signs[n]["points"], signs[n]["seconds"]))
            text = " and ".join(f"{signs[n]['how']} for {signs[n]['seconds']:.0f} seconds" for n in
                                sorted(signs, key=lambda n: n != main))
            out.append({"person": p.ids[-1], "ids": list(p.ids), "box": p.box.tolist(), "level": self.cfg.level(total),
                        "points": total, "sign": main, "signs": signs, "category": NAMES[main],
                        "reason": text[0].upper() + text[1:], "joints": sorted({j for n in signs for j in JOINTS[n]})})
        return sorted(out, key=lambda r: -r["points"])


def follow(clip: Mapping[str, Any], cfg: Settings, look: "Callable[[DistressMonitor, float], None] | None" = None,
           every: int = 1) -> DistressMonitor:
    """Run saved tracks (scripts/distress_keypoints.py) through a monitor; `look` is called after every frame."""
    monitor = DistressMonitor(cfg)
    fps, boxes, tracks, motion = float(clip["fps"]), clip["boxes"], clip["tracks"], clip["motion"]
    shape = (int(clip["size"][1]), int(clip["size"][0]))
    for i in range(0, boxes.shape[1], every):
        here = [n for n in range(len(boxes)) if np.isfinite(boxes[n, i]).all()]
        monitor.step(i / fps, {str(n): (boxes[n, i], tracks[n, i]) for n in here}, shape,
                     motion={str(n): float(motion[n, i]) for n in here if np.isfinite(motion[n, i])})
        if look is not None:
            look(monitor, i / fps)
    return monitor


def with_settings(cfg: Settings, **changes: Any) -> Settings:
    return replace(cfg, **changes)

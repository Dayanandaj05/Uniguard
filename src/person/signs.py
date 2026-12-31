"""Distress signs other than falls, followed over time for each person (docs/build/DISTRESS_SPRINT.md).

Three signs, each a plain rule on the tracker's body points and on movement inside the person's box:

    help        a hand held above the shoulder and moving to and fro, or both hands held up
    down        lying (torso near level, legs not underneath) and hardly moving
    protective  both hands held at the face or head, or crouched low with a hand there. Crouching alone is no sign: in
                body points it looks like sitting down, which happened 40 times an hour on normal footage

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

from src.person.crowd import CrowdSettings, SuddenRunning
from src.person.stillness import PictureMemory, changed_share, small_gray

SIGNS = ("help", "down", "protective")
NAMES = {"help": "Calling for help", "down": "Person down, not moving", "protective": "Protective posture",
         "running": "Sudden running"}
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
    raised: float = 0.15  # wrist this many torso lengths above the shoulder
    sure: float = 0.7  # confidence of the wrist: a guessed hand wanders about like a waving one
    clear: float = 0.3  # and this far from the nose, or it is a phone, a drink or a scratch
    swing: float = 0.05  # torso lengths the hand must come back sideways to count as a change of direction
    turns: float = 0.5  # changes of direction a second, over the last 3 s at most
    lift: float = 0.9  # arms raised and lowered: height of one swing, in torso lengths
    peak: float = 0.15  # and it must end at least this far above the shoulder
    lifts: int = 5  # swings (up or down) before it counts; reaching for something once takes two
    # down
    level_deg: float = 50.0  # torso further than this from upright
    legs_under: float = 0.9  # ankles this many torso lengths below the hips: standing and bending, not lying
    wide: float = 1.25  # box width over height, used only when the torso is hidden
    still: float = 0.10  # share of the box that changes; below this nobody is moving
    # protective
    face: float = 0.80  # wrist to nose, in shoulder widths
    crouch: float = 0.6  # ankle height under the hip, in torso lengths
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


def hand_up(place: tuple[float, float, float, float], cfg: Settings) -> bool | None:
    """Is a hand at (sideways, height, confidence, distance from the nose) held up, away from the head?"""
    if place[1] <= cfg.raised or place[3] <= cfg.clear:
        return False
    return True if place[2] >= cfg.sure else None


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
            from_nose = 9.0 if k[NOSE, 2] < cfg.conf else float(np.linalg.norm(w[:2] - k[NOSE, :2])) / size
            facts["hands"][side] = ((w[0] - base[0]) / size, (base[1] - w[1]) / size, float(w[2]), from_nose)
            facts["up"][side] = hand_up(facts["hands"][side], cfg)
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
    hands = sum(d < cfg.face for d in near)
    facts["covering"] = True if hands == 2 else None if nose is None or (len(near) < 2 and hands == len(near)) else False
    facts["cowering"] = None if facts["crouched"] is None or not near else bool(facts["crouched"] and hands)
    if facts["lying"]:  # arms of somebody falling or lying point anywhere; `down` is the sign for them
        facts["up"], facts["both_up"] = [None if u is None else False for u in facts["up"]], False
    return facts


@dataclass
class Timer:
    """How long something has held; short gaps are bridged."""

    gap_s: float  # how long "unknown" is bridged
    stop_s: float = 0.5  # how long a clear "no" is bridged
    since: float | None = None
    last: float | None = None

    def update(self, t: float, state: "bool | None") -> float:
        """Seconds so far. `None` (unknown) keeps the time but adds none after `gap_s`."""
        if state:
            if self.since is None:
                self.since = t
            self.last = t
        elif self.since is not None and t - self.last > (self.gap_s if state is None else min(self.gap_s, self.stop_s)):
            self.since = self.last = None
        return 0.0 if self.since is None else self.last - self.since


@dataclass
class Person:
    """One person's recent past. `ids` grows when the tracker renames them."""

    ids: list[str]
    box: np.ndarray
    seen: float
    hands: "tuple[Hand, Hand]" = field(default_factory=lambda: (Hand(), Hand()))
    lifts: "tuple[Lifts, Lifts]" = field(default_factory=lambda: (Lifts(), Lifts()))
    motion: deque = field(default_factory=deque)  # (t, share of the box that changed)
    timers: dict[str, Timer] = field(default_factory=dict)
    number: int = 0  # stays the same when the tracker renames the person
    born: float = 0.0
    known: float = 0.0  # last time the body points said anything about hands or torso
    spot: "np.ndarray | None" = None  # small grey picture when last seen lying
    status: dict[str, dict[str, Any]] = field(default_factory=dict)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared area over the smaller box: a person who curls up stays 'the same place'."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return float(w * h / max(min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])), 1e-6))


class Hand:
    """One hand: how long it has been up without a break, and whether it moves to and fro."""

    LOOK_S, SMOOTH_S = 3.0, 0.3

    def __init__(self) -> None:
        self.up = Timer(0.4)
        self.path: deque[tuple[float, float]] = deque()  # (time, sideways position in torso lengths) while it is up

    def update(self, t: float, place: "tuple[float, ...] | None", up: "bool | None", cfg: Settings) -> tuple[float, bool]:
        """(seconds up, waving). `place` and `up` come from `frame_facts`; None means hidden."""
        seconds = self.up.update(t, up)
        if self.up.since is None:
            self.path.clear()
            return 0.0, False
        if up and place is not None:
            self.path.append((t, place[0]))
        while self.path and self.path[0][0] < t - self.LOOK_S:
            self.path.popleft()
        if len(self.path) < 5:
            return seconds, False
        times, x = np.array(self.path).T
        span = times[-1] - times[0]
        width = max(1, round(self.SMOOTH_S * (len(x) - 1) / max(span, 1e-6))) | 1  # one noisy frame is not a movement
        x = np.convolve(np.pad(x, width // 2, mode="edge"), np.ones(width) / width, "valid")
        return seconds, span >= 1.0 and direction_changes(x, cfg.swing) >= cfg.turns * span


class Lifts:
    """One arm being raised and lowered again and again. Done with both arms it is the usual signal for help at a distance."""

    PAUSE_S = 2.0

    def __init__(self) -> None:
        self.extreme: float | None = None
        self.low: float | None = None  # lowest and highest places seen before the first whole swing
        self.high: float | None = None
        self.way, self.count, self.first, self.last, self.top = 0, 0, 0.0, -9.0, -9.0

    def update(self, t: float, place: "tuple[float, ...] | None", upright: bool, cfg: Settings) -> float:
        """Seconds of repeated raising and lowering so far, 0 until there were `cfg.lifts` swings."""
        if self.count and t - self.last > self.PAUSE_S:
            self.count, self.top = 0, -9.0
        if place is None or place[2] < cfg.sure or not upright:
            return self._seconds(cfg)
        y = place[1]
        if self.way == 0:  # an arm first seen at middle height: the first swing is measured between the two ends seen
            self.low = y if self.low is None else min(self.low, y)
            self.high = y if self.high is None else max(self.high, y)
            if self.high - self.low >= cfg.lift:
                self.way, self.extreme = (1 if y >= (self.low + self.high) / 2 else -1), y
                self.top = max(self.top, self.high)
                return self._seconds(cfg)
        if self.extreme is None:
            self.extreme = y
        elif (y - self.extreme) * self.way > 0 or self.way == 0 and abs(y - self.extreme) >= cfg.lift:
            self.way = self.way or (1 if y > self.extreme else -1)
            self.extreme = y
        elif self.way and abs(y - self.extreme) >= cfg.lift:  # turned round, and a whole swing back
            self.count += 1
            if self.count == 1:
                self.first, self.top = t, -9.0
            self.last, self.way, self.extreme = t, -self.way, y
        self.top = max(self.top, y)
        return self._seconds(cfg)

    def _seconds(self, cfg: Settings) -> float:
        return self.last - self.first if self.count >= cfg.lifts and self.top >= cfg.peak else 0.0


def direction_changes(x: np.ndarray, swing: float) -> int:
    """How often a path turns round, counting only turns after which it comes back by at least `swing`."""
    turns, extreme, way = 0, x[0], 0
    for v in x[1:]:
        if way >= 0 and v > extreme or way <= 0 and v < extreme:
            way = way or (1 if v > extreme else -1)
            extreme = v
        elif way and abs(v - extreme) >= swing:
            turns, way, extreme = turns + 1, -way, v
    return turns


class DistressMonitor:
    """Feed it every tracked frame; `report` says how each person looks now."""

    def __init__(self, cfg: Settings | None = None, rest_areas: "list[list[list[float]]] | None" = None,
                 crowd: CrowdSettings | None = None) -> None:
        self.crowd = SuddenRunning(crowd)
        self.cfg = cfg or Settings()
        self.rest_areas = rest_areas or []  # polygons in fractions of the picture where lying is expected
        self.people: list[Person] = []
        self.memory = PictureMemory()
        self._count = 0
        self.latest: dict[int, dict[str, Any]] = {}  # strongest report per person since `take`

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
        self._count += 1
        new = Person([tid], box, t, number=self._count, born=t, known=t, timers={"both_up": Timer(self.cfg.gap_s), "down": Timer(self.cfg.down_gap_s, stop_s=1.5),
                                            "covering": Timer(self.cfg.gap_s), "cowering": Timer(self.cfg.gap_s)})
        self.people.append(new)
        return new

    def _patience(self, p: Person) -> float:
        return 60.0 if p.timers["down"].since is not None else 2.0

    def resting(self, box: np.ndarray, shape: tuple[int, int]) -> bool:
        """Is the middle of this box in an area where lying is expected?"""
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
            if f["lying"] is not None or any(h is not None for h in f["hands"]):
                p.known = t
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
        run = self.crowd.step(t, people)
        if run is not None:  # person number 0: the whole scene, not one person
            self.latest[0] = {"number": 0, "born": t, "at": t, "seconds": run["seconds"], "ids": run["people"], "points": 2,
                              "person": None, "level": "Potential", "sign": "running", "signs": {"running": {}},
                              "category": NAMES["running"], "reason": run["reason"], "joints": []}
        for r in self.report():
            old = self.latest.get(r["number"])
            if old is None or (r["points"], r["seconds"]) >= (old["points"], old["seconds"]):
                self.latest[r["number"]] = dict(r, at=t)

    def take(self) -> list[dict[str, Any]]:
        """The strongest report of each person since the last call: a sign that ended between two windows still counts."""
        found, self.latest = self.latest, {}
        return sorted(found.values(), key=lambda r: -r["points"])

    def unknown(self) -> list[str]:
        """People in view whose body points have been hidden for 2 s: nothing can be said about them."""
        newest = max((p.seen for p in self.people), default=0.0)
        return [p.ids[-1] for p in self.people if p.seen == newest and newest - p.known >= 2.0]

    def _signs(self, p: Person, t: float, f: Mapping[str, Any], shape: tuple[int, int]) -> None:
        cfg, status = self.cfg, p.status
        best, signalling = 0.0, []
        for hand, lifts, place, up in zip(p.hands, p.lifts, f["hands"], f["up"]):
            seconds, moving = hand.update(t, place, up, cfg)
            best = max(best, seconds if moving else 0.0)
            signalling.append(lifts.update(t, place, not f["lying"], cfg))
        both = p.timers["both_up"].update(t, f["both_up"])
        seconds, how = max((both, "both hands held up"), (best, "one hand raised and waving"),
                           (min(signalling), "arms raised and lowered again and again"))
        status["help"] = {"seconds": seconds, "how": how}
        quiet = None if not p.motion else float(np.median([m for _, m in p.motion])) < cfg.still
        lying = f["lying"] if not self.resting(p.box, shape) else False
        self._status_down(p, t, False if lying is False else None if lying is None or quiet is None else quiet)
        covering, cowering = (p.timers[n].update(t, f[n]) for n in ("covering", "cowering"))
        status["protective"] = {"seconds": max(covering, cowering), "how": "both hands held at the face or head"
                                if covering >= cowering else "crouched low with a hand at the face or head"}

    def _status_down(self, p: Person, t: float, state: "bool | None") -> None:
        p.status["down"] = {"seconds": p.timers["down"].update(t, state), "how": "lying and hardly moving"}

    def help_share(self) -> float:
        """For the timeline only: the longest call for help being held now, as a share of the time it needs (1 = enough)."""
        newest = max((p.seen for p in self.people), default=0.0)
        held = [p.status["help"]["seconds"] for p in self.people if p.seen == newest and "help" in p.status]
        hold = self.cfg.hold_s["help"]
        return min(max(held, default=0.0) / hold, 1.25) if self.cfg.on.get("help") else 0.0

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
            out.append({"number": p.number, "born": p.born, "seconds": signs[main]["seconds"], "person": p.ids[-1], "ids": list(p.ids), "box": p.box.tolist(), "level": self.cfg.level(total),
                        "points": total, "sign": main, "signs": signs, "category": NAMES[main],
                        "reason": text[0].upper() + text[1:], "joints": sorted({j for n in signs for j in JOINTS[n]})})
        return sorted(out, key=lambda r: -r["points"])


def follow(clip: Mapping[str, Any], cfg: Settings, look: "Callable[[DistressMonitor, float], None] | None" = None,
           every: int = 1) -> DistressMonitor:
    """Run saved tracks (scripts/distress_keypoints.py) through a monitor; `look` is called after every frame."""
    monitor = DistressMonitor(cfg, crowd=CrowdSettings(on=False))  # as the app: sudden running is off by default
    fps, boxes, tracks, motion = float(clip["fps"]), clip["boxes"], clip["tracks"], clip["motion"]
    shape = (int(clip["size"][1]), int(clip["size"][0]))
    for i in range(0, boxes.shape[1], every):
        here = [n for n in range(len(boxes)) if np.isfinite(boxes[n, i]).all()]
        monitor.step(i / fps, {str(n): (boxes[n, i], tracks[n, i]) for n in here}, shape,
                     motion={str(n): float(motion[n, i]) for n in here if np.isfinite(motion[n, i])})
        if look is not None:
            look(monitor, i / fps)
    return monitor


def for_camera(rules: Any) -> DistressMonitor:
    """A monitor with one camera's switches, times and rest areas (src/rules/zones.CameraRules)."""
    from src.rules.zones import SIGN_DEFAULTS

    chosen = {**SIGN_DEFAULTS, **rules.signs}  # a sign the settings do not mention keeps its default
    cfg = replace(Settings(), on={s: chosen[s]["on"] for s in SIGNS}, hold_s={s: chosen[s]["seconds"] for s in SIGNS})
    crowd = CrowdSettings(on=chosen["running"]["on"], seconds=chosen["running"]["seconds"])
    return DistressMonitor(cfg, [z.polygon for z in rules.zones if z.rest], crowd)

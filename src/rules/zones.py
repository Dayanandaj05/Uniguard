"""Per-camera rule settings: zones drawn on the picture, how long is too long, and allowed hours.

Polygons are stored in fractions of the picture (0..1), so a setting survives a change of resolution.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


SIGN_DEFAULTS = {"help": {"on": True, "seconds": 2.0}, "down": {"on": True, "seconds": 10.0},
                 "protective": {"on": True, "seconds": 5.0}, "running": {"on": False, "seconds": 1.0}}
SIGN_LIMITS = {"help": (2, 60), "down": (3, 600), "protective": (2, 120), "running": (1, 30)}  # seconds the operator may choose


@dataclass
class Zone:
    """One area of the picture and what is not allowed in it. A rule that is None or False is off."""

    name: str
    polygon: list[list[float]]  # [[x, y], ...] in fractions of width and height
    entry: bool = False  # alert when somebody comes in
    loiter_s: float | None = None  # alert when somebody stays this long
    hours: list[list[str]] | None = None  # allowed [from, to] times, "HH:MM"; presence at other times alerts
    ignore: bool = False  # people here are expected (a till, a bench): never counted as loitering anywhere
    rest: bool = False  # lying here is expected (a bed, a sofa): never reported as a person down


@dataclass
class CameraRules:
    zones: list[Zone] = field(default_factory=list)
    left_object_s: float | None = None  # alert when an unattended object has stood this long
    removed_object_s: float | None = None  # alert when something that was there has been gone this long
    movers: bool = False  # also treat moving regions as people: for high or distant cameras
    sensitivity: str = "balanced"  # quiet, balanced or sensitive (src/live/presets.py)
    # distress signs (src/person/signs.py): each {"on": bool, "seconds": how long it must last}
    signs: dict[str, dict[str, Any]] = field(default_factory=lambda: {k: dict(v) for k, v in SIGN_DEFAULTS.items()})
    suspicious: str = "off"  # experimental: off, person (per-person model) or shop (sentences, src/experts/shop_words.py)


_TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d|24:00")


def validate(data: Mapping[str, Any]) -> CameraRules:
    """Build settings from JSON, refusing anything the rules could not apply (the web editor sends this)."""
    zones, names = [], set()
    for raw in data.get("zones", []):
        zone = Zone(**raw)
        zone.name = str(zone.name).strip()[:40]
        if not zone.name or zone.name in names:
            raise ValueError("Every zone needs its own name.")
        names.add(zone.name)
        if len(zone.polygon) < 3 or not all(len(p) == 2 and all(0 <= float(v) <= 1 for v in p) for p in zone.polygon):
            raise ValueError(f"Zone {zone.name}: draw at least three points inside the picture.")
        if zone.loiter_s is not None and not 1 <= float(zone.loiter_s) <= 86400:
            raise ValueError(f"Zone {zone.name}: the loitering time must be between 1 second and 1 day.")
        for pair in zone.hours or []:
            if len(pair) != 2 or not all(_TIME.fullmatch(str(t)) for t in pair):
                raise ValueError(f"Zone {zone.name}: give allowed hours as HH:MM, from and to.")
        zones.append(zone)
    out = CameraRules(zones, movers=bool(data.get("movers", False)))
    out.sensitivity = str(data.get("sensitivity", "balanced"))
    if out.sensitivity not in ("quiet", "balanced", "sensitive"):
        raise ValueError("Sensitivity must be quiet, balanced or sensitive.")
    out.suspicious = str(data.get("suspicious", "off"))
    if out.suspicious not in ("off", "person", "shop"):
        raise ValueError("Suspicious activity must be off, person or shop.")
    for name, given in dict(data.get("signs") or {}).items():
        if name not in SIGN_LIMITS:
            raise ValueError("Unknown distress sign.")
        low, high = SIGN_LIMITS[name]
        seconds = float(given.get("seconds", SIGN_DEFAULTS[name]["seconds"]))
        if not low <= seconds <= high:
            raise ValueError(f"Distress signs: the time must be between {low} and {high} seconds.")
        out.signs[name] = {"on": bool(given.get("on", True)), "seconds": seconds}
    for key in ("left_object_s", "removed_object_s"):
        value = data.get(key)
        if value is not None:
            if not 2 <= float(value) <= 3600:
                raise ValueError("Object times must be between 2 seconds and 1 hour.")
            setattr(out, key, float(value))
    return out


def load(path: Path) -> CameraRules:
    return validate(json.loads(path.read_text())) if path.is_file() else CameraRules()


def save(path: Path, rules: CameraRules) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(rules), indent=2))


def inside(point: tuple[float, float], polygon: list[list[float]]) -> bool:
    """Ray casting: is the point (in the polygon's units) inside it?"""
    x, y = point
    hit = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def allowed_now(hours: list[list[str]], clock: dt.datetime) -> bool:
    """Is this time of day inside one of the allowed spans? A span may run past midnight (22:00 to 06:00)."""
    now = clock.strftime("%H:%M")
    for start, end in hours:
        if (start <= now < end) if start <= end else (now >= start or now < end):
            return True
    return False

"""One event, one incident: open, update and close.

After every window each module says how it currently sees the scene ("modules" in the window record of
`WindowDecider`). An incident is opened when a module first reports something, updated while it keeps
reporting (whatever tracker ID the person has by then), and closed after it has been quiet for
`close_after_s`. Violence, distress, suspicious activity and each behaviour rule are separate incidents that can overlap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

# Watch is suspicious activity: its live model catches only about half of cases, so it never sounds an alarm.
RANK = {"Normal": 0, "Watch": 1, "Potential": 2, "Critical": 3}
MODULE_NAMES = {"violence": "Violence", "distress": "Distress", "suspicious": "Suspicious activity",
                # behaviour rules (src/rules/), one incident per kind
                "entry": "Zone entry", "loitering": "Loitering", "after_hours": "After hours",
                "left": "Object left", "removed": "Object removed"}
SIGN = "sign "  # "sign 3": the distress signs of the third person seen, one incident per person


def module_name(module: str) -> str:
    return "Distress" if module.startswith(SIGN) else MODULE_NAMES[module]


@dataclass
class Incident:
    """An incident that has not closed yet."""

    module: str  # "violence", "distress" or "suspicious"
    category: str
    level: str
    started: float  # stream seconds
    last_active: float
    peak_score: float | None
    threshold: float | None
    reason: str
    people: list[str] = field(default_factory=list)  # every tracker ID named while it was open
    attribution: str = "heuristic attribution"
    row: int | None = None  # database id, set by the caller

    @property
    def person(self) -> str:
        return ",".join(self.people)


@dataclass(frozen=True)
class Change:
    """What happened to an incident in this window."""

    kind: str  # "opened", "escalated", "updated" or "closed"
    incident: Incident
    info: Mapping[str, Any]  # the module's report that caused it (empty for "closed")


class IncidentManager:
    """Keeps at most one open incident per module."""

    def __init__(self, close_after_s: float = 30.0, watch_modules: tuple[str, ...] = ("suspicious",)) -> None:
        self.close_after_s, self.watch_modules = close_after_s, watch_modules
        self.open: dict[str, Incident] = {}

    def level_of(self, module: str, level: str) -> str:
        if level == "Normal":
            return level
        return "Watch" if module in self.watch_modules else level

    def update(self, t: float, reports: Mapping[str, Mapping[str, Any]]) -> list[Change]:
        """Apply one window that ends at stream time `t`."""
        changes = []
        for module, info in reports.items():
            level = self.level_of(module, info["level"])
            current = self.open.get(module)
            if level == "Normal":
                continue
            people = [p for p in str(info.get("person") or "").split(",") if p and p != "None"]
            if current is None:
                current = Incident(module, info["category"], level, info.get("event_s", t), t, info.get("score"),
                                   info.get("threshold"), info["reason"], people,
                                   info.get("attribution", "heuristic attribution"))
                self.open[module] = current
                changes.append(Change("opened", current, info))
                continue
            current.last_active = t
            current.people += [p for p in people if p not in current.people]
            score = info.get("score")
            if score is not None and (current.peak_score is None or score > current.peak_score):
                current.peak_score = score
            if module.startswith(SIGN) or info.get("follow_up"):  # "for 12 seconds" goes on counting
                current.reason = info["reason"]
            escalated = RANK[level] > RANK[current.level]
            # a fall outranks a posture, even at the same level
            if escalated or (info["category"] == "fall" and current.category != "fall"):
                current_category = current.category
                current.level, current.category = max(level, current.level, key=RANK.get), info["category"]
                current.reason, current.threshold = info["reason"], info.get("threshold")
                if info["category"] != current_category:  # a fall's score is not comparable with a posture's
                    current.peak_score = score
                changes.append(Change("escalated", current, info))
            else:
                changes.append(Change("updated", current, info))
        for module, current in list(self.open.items()):
            if t - current.last_active >= self.close_after_s:
                del self.open[module]
                changes.append(Change("closed", current, {}))
        return changes

    def close_all(self) -> list[Change]:
        """Close whatever is still open (the camera stopped)."""
        changes = [Change("closed", i, {}) for i in self.open.values()]
        self.open.clear()
        return changes

    def worst(self) -> Incident | None:
        """The most serious open incident."""
        return max(list(self.open.values()), key=lambda i: (RANK[i.level], i.started), default=None)  # a copy: read by other threads

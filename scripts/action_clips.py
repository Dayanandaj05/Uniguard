"""KTH and UTD-MHAD clip selection for the crouch and arm-motion rules, split by subject.

KTH: boxing (positive) vs walking (negative); subjects 1-16 tuning, 17-25 test.
UTD-MHAD: squat and front boxing (positives for their rules) vs sit/stand/walk; subjects 1-5 tuning, 6-8 test.
These are exercise and sports actions standing in for distress behaviour: state that in the report.
"""
from __future__ import annotations

import re
from pathlib import Path

UTD_ACTIONS = {13: "boxing", 22: "walk_in_place", 23: "walk_in_place", 24: "sit_stand", 25: "sit_stand", 27: "squat"}


def parse(name: str) -> dict[str, str | int] | None:
    """Manifest fields from a file name, or None if the clip is not used."""
    m = re.match(r"person(\d+)_(boxing|walking)_d(\d)", name)
    if m:
        subject = int(m[1])
        return {"source": "kth", "subject": subject, "action": m[2], "split": "tuning" if subject <= 16 else "test"}
    m = re.match(r"a(\d+)_s(\d+)_t(\d+)_color", name)
    if m and int(m[1]) in UTD_ACTIONS:
        subject = int(m[2])
        return {"source": "utd", "subject": subject, "action": UTD_ACTIONS[int(m[1])],
                "split": "tuning" if subject <= 5 else "test"}
    return None


def select(folder: Path, split: str) -> list[tuple[Path, dict[str, str | int]]]:
    out = []
    for p in sorted(folder.rglob("*.avi")):
        meta = parse(p.name)
        if meta and meta["split"] == split:
            out.append((p, meta))
    return out

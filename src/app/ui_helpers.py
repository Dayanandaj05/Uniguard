"""Pure helpers of the dashboard (no Streamlit), so they can be tested."""
from __future__ import annotations

from pathlib import Path


def fmt_ids(who) -> str:
    """'ID 5', 'IDs 4 and 6' or 'no one singled out' from a track_id field such as "4,6"."""
    ids = [t for t in str(who or "").split(",") if t and t != "None"]
    return "no one singled out" if not ids else f"ID {ids[0]}" if len(ids) == 1 else \
        "IDs " + ", ".join(ids[:-1]) + " and " + ids[-1]


def evidence_file(folder: Path, path: str | None) -> Path | None:
    """An evidence file of a run: the recorded path, else the same name under the run's own folder
    (so a run folder that was moved or copied still shows its evidence)."""
    if not path:
        return None
    recorded = Path(path)
    for candidate in (recorded, folder / "evidence" / recorded.name):
        if candidate.is_file():
            return candidate
    return None


def top_level(result: dict) -> str:
    """Highest level over windows and alerts (a suspicious-activity alert can leave its window Normal)."""
    order = ["Normal", "Potential", "Critical"]
    levels = [w["level"] for w in result["windows"]] + [a.get("level", "Normal") for a in result["alerts"]]
    return max(levels or ["Normal"], key=order.index)

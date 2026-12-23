"""Pure helpers of the dashboard (no Streamlit), so they can be tested."""
from __future__ import annotations

from pathlib import Path


def fmt_ids(who, later: dict | None = None) -> str:
    """'ID 5', 'IDs 4 and 6' or 'no one singled out' from a track_id field such as "4,6".

    `later` ({id: [later ids]}, from the alert's later_track_ids) adds "(likely later ID 11)" where the tracker gave the same
    person a new ID."""
    ids = [t for t in str(who or "").split(",") if t and t != "None"]
    later = later or {}
    ids = [t + (f" (likely later ID {', '.join(later[t])})" if later.get(t) else "") for t in ids]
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


POSTURE_CUES = {"fall", "lying", "lying_down", "crouch", "crouching", "hands_over_face", "raising_hands"}


def module_label(alert: dict) -> str:
    """The module that raised an alert: its "module" field, or (older runs) one inferred from its category."""
    if alert.get("module"):
        return str(alert["module"])
    category = str(alert.get("category") or "").lower()
    if category == "violence":
        return "Violence"
    if category in POSTURE_CUES:
        return "Distress"
    return "Suspicious activity" if category else "Alert"


def forget_stale_run(state, source: tuple) -> None:
    """Drop the shown result when the chosen clip or upload changes, so it never sits under another video's name."""
    if state.get("source") != source:
        state.pop("run", None)
        state.pop("recorded", None)
        state["source"] = source


def demo_results(results: dict) -> tuple[list[dict], str]:
    """Rows and note for the Results screen: only models that are in the demo (or a stated variant of one).

    Figures of research models left out of the demo are easy to quote as the demo's own, so they are not shown."""
    rows = [r for r in results["rows"] if "NOT in the demo" not in r["model"]]
    note = results.get("note", "")
    for stale in ("Rows marked NOT in the demo are research results. ",
                  "Work in progress: larger models are training overnight; their results are not included here."):
        note = note.replace(stale, "")
    return rows, note


def clip_order(path) -> str:
    """Sort key of the prepared clips: by name, so 1 to 6 whatever the file type."""
    return Path(path).name


def clip_label(stem: str, videomae: bool) -> str:
    """Dropdown text. Clip 6 is a miss only for the CATA model, so the VideoMAE build must not call it one."""
    text = stem.replace("_", " ")
    return text.replace("missed fight failure case", "fight the previous model missed") if videomae else text


def violence_reason(score: float, ids) -> str:
    """Alert sentence for violence; says plainly when the tracker could single nobody out."""
    first = f"The violence model scored this 5-second window {score:.2f}."
    who = fmt_ids(*ids)
    if who == "no one singled out":
        return f"{first} No one is singled out: nobody was tracked long enough."
    return f"{first} The people named ({who}) are a guess from their movement, not a verified identification."

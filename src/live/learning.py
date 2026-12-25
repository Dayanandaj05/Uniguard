"""The learning loop: collect what the operator reviewed, export it, and measure a candidate against it.

Nothing here changes what the live system uses. It writes files; a person decides whether to apply them.
The candidate is the simplest honest one: a higher threshold for this camera, per module, that removes as many
alerts marked false as possible while keeping every alert marked confirmed. It only knows about alerts that were
raised, so it can say nothing about events the system missed.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

from src.live.store import IncidentStore

MIN_EACH = 5  # fewer reviewed alerts of either kind than this is too little to move a threshold on


def reviewed(store: IncidentStore) -> list[dict[str, Any]]:
    return [r for r in store.recent(100000) if r["review"]]


def export(store: IncidentStore, out: Path) -> int:
    """Copy each reviewed incident's evidence into out/<verdict>/ and list them in out/labels.csv."""
    rows = reviewed(store)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "labels.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["incident", "verdict", "module", "level", "peak_score", "model_version", "folder"])
        for r in rows:
            source = store.evidence_folder(r["id"])
            target = out / r["review"].replace(" ", "_") / source.name
            if source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)
            writer.writerow([r["id"], r["review"], r["module"], r["level"], r["peak_score"], r["model_version"],
                             str(target.relative_to(out)) if source.is_dir() else ""])
    return len(rows)


def candidate(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per module with scores: how many reviewed false alerts a higher threshold would have removed."""
    out: dict[str, dict[str, Any]] = {}
    for module in sorted({r["module"] for r in rows}):
        scored = [r for r in rows if r["module"] == module and r["peak_score"] is not None]
        real = [float(r["peak_score"]) for r in scored if r["review"] == "confirmed"]
        false = [float(r["peak_score"]) for r in scored if r["review"] == "false alarm"]
        row: dict[str, Any] = {"confirmed": len(real), "false_alarms": len(false), "threshold": None, "removed": 0}
        if len(real) >= MIN_EACH and len(false) >= MIN_EACH:
            row["threshold"] = min(real)
            row["removed"] = sum(score < min(real) for score in false)
        else:
            row["note"] = f"needs at least {MIN_EACH} confirmed and {MIN_EACH} false alerts with a score"
        out[module] = row
    return out


def write_report(store: IncidentStore, out: Path) -> dict[str, Any]:
    count = export(store, out)
    report = {"data_source": "operator reviews of this installation's own alerts", "reviewed": count,
              "applied": False, "modules": candidate(reviewed(store))}
    (out / "candidate.json").write_text(json.dumps(report, indent=1))
    return report

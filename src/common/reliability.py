"""Say in words how often a violence score of this size was right in validation."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "configs" / "reliability_violence.json"
MEASURED_FOR = ("demo-new", "demo-falls", "demo-scene")  # model sets whose violence model is the one the table was measured on
SURE, UNSURE = 0.8, 0.2


def violence_reliability(score: float | None, model_set: str, table: Path = TABLE) -> str | None:
    """A sentence about a violence score, or None if nothing was measured for this model."""
    if score is None or model_set not in MEASURED_FOR or not table.is_file():
        return None
    for band in json.loads(table.read_text())["bands"]:
        if band["from"] <= score < band["to"] or (band["to"] >= 1.0 and score >= band["from"]):
            share = band["fraction_violent"]
            lead = "Uncertain. " if UNSURE <= share < SURE else ""
            return (f"{lead}In validation, {round(share * 100)} in 100 clips scoring "
                    f"{band['from']:.2f} to {band['to']:.2f} were violent. Half of those clips were fights, so on a "
                    f"quiet camera expect more false alarms than this suggests.")
    return None

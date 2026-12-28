"""What the Performance and System screens show: read from result and config files, never typed in here."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / "configs" / "web_performance.yaml"
FUNCTIONS = ROOT / "docs" / "build" / "FUNCTIONS.md"

PAPERS = [
    {"paper": "Paper 1: violence detection with context-aware temporal attention",
     "use": "Violence over each 5-second window. The paper's MobileNetV2-LSTM is reproduced; the default build "
            "replaces it with a fine-tuned VideoMAE video transformer, a stated change."},
    {"paper": "Paper 2: multi-modal distress detection",
     "use": "Falls (a video model by default; a classifier on body keypoints can be chosen instead) and held postures, with optional Telegram messages. "
            "Face emotion is not used in alerts; gender is not built."},
    {"paper": "Paper 3: explainable suspicious-activity recognition",
     "use": "YOLOv8 and DeepSORT find and follow people; a CNN-LSTM scores each person, with a heatmap. That score is off by default: it did not work in a shop it had never seen."},
]


def module_names(model_set: str, mode: str = "person") -> dict[str, str]:
    """What the System screen calls the fall and suspicious-activity models of a model set."""
    falls = "Temporal network" if model_set == "demo-falls" else "Random forest"
    falls = "Two fine-tuned VideoMAE models (whole picture, and around the people); person named" \
        if model_set in ("demo-final", "demo-falls-video") else falls
    suspicious = "Scene model (CLIP + VideoMAE), whole view" if model_set == "demo-scene" else "Per-person CNN-LSTM"
    suspicious = {"off": "Off (experimental; see Camera setup)", "shop": "CLIP with fixed sentences (experimental)"}.get(mode, suspicious)
    return {"Falls": f"{falls} {'from' if 'VideoMAE' in falls else 'on'} body keypoints, and posture rules", "Suspicious activity": suspicious}


def _as_live(want: Mapping[str, Any]) -> dict[str, Any] | None:
    """Figures for the same model judged in 5-second windows, where they were measured."""
    if "as_live" not in want:
        return None
    got = json.loads((ROOT / want["as_live"]).read_text())["live"]["cauca"]
    return {"recall": got["recall"], "false_alarm_rate": got["false_alarm_rate"], "source": want["as_live"]}


def function_status(table: Path = FUNCTIONS) -> list[dict[str, str]]:
    """Name, status and main gap of every function, from the one table that records them."""
    if not table.is_file():
        return []
    rows = []
    for line in table.read_text().splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 7 and cells[1][:1] == "F" and cells[1][1:].isdigit():
            rows.append({"name": cells[2], "status": cells[4], "gap": cells[6]})
    return rows


def performance(model_name: str, thresholds: Mapping[str, float], selection: Path = SELECTION,
                off: tuple[str, ...] = ()) -> dict[str, Any]:
    """Rows for the models in use, and every other measured row separately. `off`: categories switched off on this camera."""
    spec = yaml.safe_load(selection.read_text()).get(model_name)
    if spec is None:
        return {"in_use": [], "other": [], "papers": [], "source": None,
                "problem": f"No results are listed for the model set '{model_name}'."}
    path = ROOT / spec["results"]
    results = json.loads(path.read_text())
    rows, used, missing = results["rows"], [], []
    chosen = [w for w in spec["in_use"] if w["category"] not in off]
    for want in chosen:
        match = [i for i, r in enumerate(rows)
                 if (r["category"], r["dataset"], r["n"]) == (want["category"], want["dataset"], want["n"])
                 and want["model"] in r["model"]]
        live = thresholds.get(want["threshold_key"])
        if len(match) != 1 or live is None or abs(live - want["threshold"]) > 0.001:
            missing.append(want["category"])
            continue
        used.append(match[0])
    shown = [w for w in chosen if w["category"] not in missing]
    files = [spec[k] for k in ("unseen", "unseen_signs") if k in spec]
    unseen = [r for f in files for r in json.loads((ROOT / f).read_text())["rows"]]
    return {"unseen": [r for r in unseen if "threshold_key" not in r
                       or abs(thresholds.get(r["threshold_key"], -1.0) - r["threshold"]) <= 0.001],
            "source": spec["results"],
            "in_use": [dict(rows[i], threshold=thresholds[w["threshold_key"]], as_live=_as_live(w))
                       for i, w in zip(used, shown)],
            "other": [dict(r, model=r["model"].replace(" (in this demo)", "")) for i, r in enumerate(rows) if i not in used],
            "papers": results.get("papers", []),
            "problem": None if not missing else
            "No measured figure matches the live threshold for: " + ", ".join(missing) + "."}

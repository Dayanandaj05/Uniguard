"""Distress signs on the LOCKED sets, scored once after docs/build/PREREG_DISTRESS.md. CPU, about two minutes.

    python scripts/distress_final.py             # refuses to run before the plan is committed, or a second time

Works from the saved tracks (scripts/distress_keypoints.py run locked). Every clip goes through the live app's monitor with
its default settings. A clip counts as fired when the sign has lasted for its set time (a Watch entry), and separately when
it reached an alert. Writes outputs/distress/final.json.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distress_tune import load  # noqa: E402
from src.person.signs import SIGNS, Settings, follow  # noqa: E402

LOCKED, OUT = ROOT / "cache/distress_sprint/locked", ROOT / "outputs/distress/final.json"
NORMAL = ROOT / "cache/kaggle_runs/night-kp-meva-lock/out"
PLAN = "docs/build/PREREG_DISTRESS.md"


def fired(path: Path) -> dict:
    """Per sign: did it last long enough (watch), did it reach an alert; and the separate events for hourly counts."""
    clip, events, open_, seen = load(path), [], {}, {s: {"watch": False, "alert": False} for s in SIGNS}

    def look(monitor, t):
        for r in monitor.report():
            alert = r["level"] in ("Potential", "Critical")
            for s in r["signs"]:
                seen[s]["watch"] = True
                seen[s]["alert"] |= alert
            old = open_.get(r["number"])
            if old is None or t - old["last"] > 30.0:  # the app closes an incident after 30 quiet seconds
                open_[r["number"]] = old = {"signs": set(), "alert": False, "last": t, "from": round(t, 1)}
                events.append(old)
            old["signs"] |= set(r["signs"])
            old["alert"] |= alert
            old["last"] = t

    follow(clip, Settings(), look, max(1, round(float(clip["fps"]) / 10)))
    return {"clip": path.stem, "seconds": clip["boxes"].shape[1] / float(clip["fps"]), "tracked": len(clip["boxes"]) > 0,
            "fired": seen, "events": [{"signs": sorted(e["signs"]), "alert": e["alert"], "from": e["from"]} for e in events]}


def wanted(path: Path) -> bool:
    """The takes named in DISTRESS_LOCKED.md: both of waving, the first of every other MCAD action."""
    return path.suffix in (".mp4", ".avi") and (path.parent.name != "mcad" or "_A02_" in path.name or path.name.endswith("_S01.mp4"))


def interval(hits: int, n: int) -> list[float]:
    """Wilson 95% interval."""
    if not n:
        return [0.0, 1.0]
    p, z = hits / n, 1.96
    middle, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(float((middle + s * half) / (1 + z * z / n)), 4) for s in (-1, 1)]


def share(rows: list[dict], sign: str, level: str = "watch") -> dict:
    hits = sum(r["fired"][sign][level] for r in rows)
    return {"clips": len(rows), "fired": hits, "share": round(hits / max(len(rows), 1), 4), "ci95": interval(hits, len(rows))}


def summary(rows: dict[str, list[dict]], pose: dict[str, str]) -> dict:
    kth = {a: [r for r in rows["kth"] if f"_{a}_" in r["clip"]] for a in ("handwaving", "handclapping", "jogging", "running")}
    others = [r for a, v in kth.items() if a != "handwaving" for r in v]
    wave = [r for r in rows["mcad"] if "_A02_" in r["clip"]]
    rest = [r for r in rows["mcad"] if "_A02_" not in r["clip"]]
    lying = [r for r in rows["humols"] if pose[r["clip"]] == "lying"]
    upright = [r for r in rows["humols"] if pose[r["clip"]] != "lying"]
    hours = sum(r["seconds"] for r in rows["normal"]) / 3600
    events = [dict(e, video=r["clip"]) for r in rows["normal"] for e in r["events"]]
    return {
        "help": {"kth_waving_caught": share(kth["handwaving"], "help"), "kth_other_false": share(others, "help"),
                 "mcad_short_waves_caught": share(wave, "help"), "mcad_other_false": share(rest, "help"),
                 "kth_waving_alert": share(kth["handwaving"], "help", "alert"), "mcad_other_alert": share(rest, "help", "alert"),
                 "mcad_other_by_action": {a: share([r for r in rest if f"_A{a:02d}_" in r["clip"]], "help") for a in range(1, 19)
                                          if a != 2}},
        "down": {"humols_lying_12s_or_longer_caught": share([r for r in lying if r["seconds"] >= 12.0], "down"),
                 "humols_all_lying_caught": share(lying, "down"), "humols_sitting_standing_false": share(upright, "down"),
                 "mcad_false": share(rows["mcad"], "down"), "kth_false": share(rows["kth"], "down")},
        "protective": {"real_recall": "no real labelled clips", "mcad_false": share(rows["mcad"], "protective"),
                       "kth_false": share(rows["kth"], "protective"), "humols_false": share(rows["humols"], "protective")},
        "normal": {"hours": round(hours, 3), "note": "no movement data: everybody counts as motionless, so `down` is an upper bound",
                   "watch_per_hour": round(sum(not e["alert"] for e in events) / hours, 2),
                   "alerts_per_hour": round(sum(e["alert"] for e in events) / hours, 2), "events": events}}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: the locked sets are scored once.")
    if subprocess.run(["git", "log", "--oneline", "-1", "--", PLAN], cwd=ROOT, capture_output=True, text=True).stdout == "":
        sys.exit(f"{PLAN} is not committed yet.")
    if subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", PLAN], cwd=ROOT, capture_output=True,
                      text=True).stdout:
        sys.exit("Uncommitted changes in src or scripts: commit first, so that the score belongs to a known version.")
    with (ROOT / "docs/build/humols_labels.csv").open(newline="") as fh:
        pose = {r["video"]: r["pose"] for r in csv.DictReader(fh)}
    files = {k: sorted((LOCKED / k).glob("*.npz")) for k in ("kth", "mcad", "humols")} | {"normal": sorted(NORMAL.glob("*.npz"))}
    missing = {k: sum(wanted(p) for p in (LOCKED.parent / "raw/locked" / k).iterdir()) - len(files[k]) for k in ("kth", "mcad", "humols")}
    if any(missing.values()) or len(files["normal"]) != 24:
        sys.exit(f"Not every locked clip is processed yet: {missing}, normal {len(files['normal'])} of 24.")
    with ProcessPoolExecutor(6) as pool:
        rows = {k: list(pool.map(fired, v, chunksize=4)) for k, v in files.items()}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"data_source": "LOCKED: KTH people 9-25; MCAD people 16-32 on Cam05 and PTZ06; HuMoLs; MEVA lock "
                               "tracks (used once before, for falls)", "commit": commit, "settings": vars(Settings()),
                               "results": summary(rows, pose), "clips": rows}, indent=1))
    print(json.dumps(summary(rows, pose), indent=1))


if __name__ == "__main__":
    main()

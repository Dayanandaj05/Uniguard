"""Locked places through the live app and through file analysis: do both give the same answer? (PREREG_FINAL.md)

    python scripts/mission_locked_parity.py --out outputs/mission/locked_parity.json

6 CAVIAR Lisbon videos and 4 MEVA files, drawn with seed 42 from the full sorted lists before looking at any result.
Live: played at real speed as a camera, with the frozen config. File: scripts/run_pipeline.py with the same config, and for
Lisbon also the zone events the L4 scorer found. The second live playback of the MEVA files is only for this comparison:
it is not counted in L7. Finished videos are kept in --work, so the run can be resumed.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from live_parity import categories  # noqa: E402

CONFIG, SEED = "configs/demo_mission.yaml", 42
SCORES = ("violence_score", "fall_score")
RULES = {"Zone entry": "entry", "Loitering": "loitering"}


def pick() -> list[tuple[str, Path]]:
    """(set name, video) of the ten drawn videos."""
    lisbon = sorted((ROOT / "cache/mission/caviar/lisbon").glob("*.mpg"))
    listed = [x.split()[0] for x in (ROOT / "docs/build/locked_meva_normal.txt").read_text().splitlines()
              if x.strip() and not x.startswith("#")]
    meva = sorted(Path(x).stem for x in listed)
    draw = random.Random(SEED)
    return [("lisbon", v) for v in draw.sample(lisbon, 6)] + \
           [("meva", ROOT / f"cache/locked/meva_normal/{n}.mp4") for n in draw.sample(meva, 4)]


def play(video: Path, rules: dict | None, work: Path, models) -> dict:
    """One real-time playback through the live engine."""
    from src.live.config import load_live_config
    from src.live.engine import Engine
    from src.live.sources import make_source
    from src.live.store import IncidentStore

    cfg = load_live_config(None)
    cfg["camera"]["rules"] = None
    if rules is not None:
        (work / "rules.json").write_text(json.dumps(rules))
        cfg["camera"]["rules"] = str(work / "rules.json")
    tracker = models.new_tracker()
    models.warm_up(tracker)
    store = IncidentStore(work / "store")
    engine = Engine(make_source(f"file:{video}"), cfg, models, store, tracker)
    engine.start()
    ended = engine.wait_finished(900)
    status, windows = engine.status(), [{k: d.get(k) for k in (*SCORES, "delay_s")} for d in engine.decisions]
    clean = engine.stop(30)
    return {"finished": ended, "clean_stop": clean, "windows": windows, "dropped": status["dropped"],
            "counts": status["counts"], "incidents": [{k: r[k] for k in ("module", "category", "level", "stream_start")}
                                                     for r in store.recent(1000)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--work", type=Path, default=ROOT / "cache/mission/locked_parity")
    ap.add_argument("--list", action="store_true", help="print the drawn videos and stop")
    a = ap.parse_args()
    if a.list:
        print("\n".join(f"{s} {v.stem} {'here' if v.is_file() else 'MISSING'}" for s, v in pick()))
        return
    from src.live.models import LiveModels

    zones = json.loads((ROOT / "configs/cameras/caviar_lisbon_locked.json").read_text())
    offline = {r["video"]: r["found"] for r in
               json.loads((ROOT / "outputs/mission/locked_lisbon.json").read_text())["per_video"]}
    models, rows = None, []
    for name, video in pick():
        work = a.work / video.stem
        work.mkdir(parents=True, exist_ok=True)
        saved = work / "row.json"
        if not saved.is_file():
            subprocess.run([sys.executable, "scripts/run_pipeline.py", str(video), "--out", str(work / "file"),
                            "--config", CONFIG], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            result = json.loads(next((work / "file").rglob("alerts.json")).read_text())
            rules = next((r for k, r in zones.items() if video.stem.endswith(k)), None) if name == "lisbon" else None
            models = models or LiveModels(CONFIG)
            live = play(video, rules, work, models)
            by_model = [i for i in live["incidents"] if i["module"] in ("Violence", "Distress")]
            pairs = list(zip(live["windows"], result["windows"]))
            row = {"set": name, "video": video.stem, "file_alerts": categories(result["alerts"]),
                   "live_alerts": categories(by_model), "windows_file": len(result["windows"]),
                   "windows_live": len(live["windows"]),
                   "max_difference": {k: max((abs((x[k] or 0) - (y[k] or 0)) for x, y in pairs), default=0.0) for k in SCORES},
                   "live": live}
            row["same_alerts"] = row["file_alerts"] == row["live_alerts"]
            if name == "lisbon":
                row["zone_events_file"] = {k: sum(e["kind"] == k for e in offline[video.stem]) for k in RULES.values()}
                row["zone_incidents_live"] = {v: sum(i["module"] == k for i in live["incidents"]) for k, v in RULES.items()}
            saved.write_text(json.dumps(row))
        row = json.loads(saved.read_text())
        # "possible fall, uncertain" is a silent note that only live mode writes; it is listed, not compared
        alerts = [i for i in row["live"]["incidents"] if i["module"] in ("Violence", "Distress")]
        row["silent_notes_live"] = sum(i["level"] == "Watch" for i in alerts)
        row["same_with_silent_notes"] = row["same_alerts"]
        row["live_alerts"] = [list(x) for x in categories([i for i in alerts if i["level"] != "Watch"])]
        row["same_alerts"] = row["live_alerts"] == [list(x) for x in row["file_alerts"]]
        rows.append(row)
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "live"}), flush=True)
    out = {"data_source": "CAVIAR Lisbon (6) and MEVA G329/G638/G639 (4), seed 42; live at real speed against file analysis",
           "same_alerts": sum(r["same_alerts"] for r in rows),
           "same_counting_silent_notes": sum(r["same_with_silent_notes"] for r in rows), "videos": len(rows),
           "violence_within_0.02": sum(r["max_difference"]["violence_score"] <= 0.02 for r in rows), "rows": rows}
    a.out.write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()

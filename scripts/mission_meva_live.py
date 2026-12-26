"""LOCKED normal footage through the whole live app, once, at real speed (docs/build/PREREG_FINAL.md).

    python scripts/mission_meva_live.py run    --videos cache/locked/meva_normal --work cache/mission/meva_live
    python scripts/mission_meva_live.py report --work cache/mission/meva_live --out outputs/mission/locked_meva_live.json

Every video is one scene of a playlist, so tracker and alert states start fresh for each, as after a camera restart.
Stopped or crashed? Run it again: videos that were played to the end are skipped, a cut-off one is played again and its
first part is not counted. Every video is counted once; nothing is chosen by its result.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def finished(work: Path) -> dict[str, dict]:
    """Video name to its record, for every video played to its end in any part of the run."""
    done: dict[str, dict] = {}
    for log in sorted(work.glob("part*/videos.jsonl")):
        for line in log.read_text().splitlines():
            row = json.loads(line)
            done.setdefault(row["video"], row | {"part": log.parent.name})
    return done


def run(videos: Path, work: Path) -> None:
    import psutil
    import torch

    from src.live.config import load_live_config
    from src.live.engine import Engine
    from src.live.models import LiveModels
    from src.live.playlist import PlaylistSource
    from src.live.store import IncidentStore

    left = [p for p in sorted(videos.glob("[!.]*.mp4")) if p.stem not in finished(work)]
    if not left:
        print("ALL PLAYED", flush=True)
        return
    part = work / f"part{len(list(work.glob('part*'))):02d}"
    part.mkdir(parents=True)
    (part / "playlist.json").write_text(json.dumps({"clips": [{"file": str(p.absolute()), "title": p.stem} for p in left]}))
    cfg = load_live_config(None)
    cfg["camera"]["rules"] = None  # no zone, object or experimental rule: the app as it starts by default
    cfg["storage"].update(folder=str(part / "store"), max_age_days=365, max_total_mb=20000)
    models = LiveModels(cfg["models"])
    tracker = models.new_tracker()
    models.warm_up(tracker)
    source = PlaylistSource(part / "playlist.json")
    engine = Engine(source, cfg, models, IncidentStore(cfg["storage"]["folder"]), tracker)
    process, began, minute, logged = psutil.Process(), time.monotonic(), 0, 0
    engine.start()

    def note(name: str, row: dict) -> None:
        with (part / name).open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def log_videos(count: int, end: float | None = None) -> int:
        for k in range(logged, count):
            start, item = source.starts[k]
            stop = source.starts[k + 1][0] - 12.0 if k + 1 < len(source.starts) else end
            note("videos.jsonl", {"video": Path(source.items[item]["file"]).stem, "start": start, "end": stop})
        return max(count, logged)

    while not engine.finished():
        time.sleep(0.5)
        logged = log_videos(len(source.starts) - 1)
        if time.monotonic() - began >= 60 * (minute + 1):
            minute += 1
            late = [d["delay_s"] for d in list(engine.decisions)[-24:]]
            note("minutes.jsonl", {"minute": minute, "video": source.label, "state": engine.camera_state(),
                                   "rss_mb": round(process.memory_info().rss / 1e6),
                                   "mps_mb": round(torch.mps.driver_allocated_memory() / 1e6),
                                   "delay_max_s": round(max(late), 2) if late else None, "counts": dict(engine.counts),
                                   "dropped": engine.status()["dropped"],
                                   "restarts": sum(w.restarts for w in engine.workers)})
    log_videos(len(source.starts), engine._last_ts)
    print("stopped cleanly", engine.stop(30), "ALL PLAYED", flush=True)


def report(work: Path, out: Path) -> None:
    from scipy.stats import chi2

    from src.live.store import IncidentStore

    done = finished(work)
    stores = {p.name: IncidentStore(p / "store").recent(1000000) for p in sorted(work.glob("part*")) if (p / "store").is_dir()}
    incidents, seconds, cameras = [], 0.0, {}
    for name, v in done.items():
        length = v["end"] - v["start"]
        seconds += length
        camera = name.split(".")[-2]
        cameras.setdefault(camera, {"hours": 0.0, "alerts": 0})["hours"] += length / 3600
        for r in stores[v["part"]]:
            if v["start"] - 1e-6 <= r["stream_end"] <= v["end"] + 6:
                incidents.append({"video": name, "camera": camera, "at_s": round(r["stream_start"] - v["start"], 1),
                                  **{k: r[k] for k in ("module", "category", "level", "peak_score", "reason")}})
                cameras[camera]["alerts"] += r["level"] != "Watch"
    hours = seconds / 3600

    def rate(n: int) -> dict:
        """Alerts per hour with the exact 95% Poisson interval."""
        low = chi2.ppf(0.025, 2 * n) / 2 if n else 0.0
        return {"alerts": n, "per_hour": round(n / hours, 2), "ci95": [round(low / hours, 2),
                                                                      round(chi2.ppf(0.975, 2 * n + 2) / 2 / hours, 2)]}

    alarms = [i for i in incidents if i["level"] != "Watch"]
    minutes = [json.loads(x) for p in sorted(work.glob("part*/minutes.jsonl")) for x in p.read_text().splitlines()]
    kinds = sorted({f"{i['module']}: {i['category']}" for i in alarms})
    result = {"data_source": "MEVA cameras G329, G638, G639 (locked; CC BY 4.0; 720p), whole live app at real speed",
              "note": "scripted everyday activity, not hand-checked: every alert is counted as false",
              "videos": len(done), "hours": round(hours, 2), "all_alerts": rate(len(alarms)),
              "critical": rate(sum(i["level"] == "Critical" for i in alarms)),
              "by_category": {k: rate(sum(f"{i['module']}: {i['category']}" == k for i in alarms)) for k in kinds},
              "silent_watch_entries": rate(len(incidents) - len(alarms)),
              "by_camera": {k: {"hours": round(v["hours"], 2), "alerts": v["alerts"]} for k, v in sorted(cameras.items())},
              "memory_mb": {"first_hour_max": max((m["rss_mb"] for m in minutes[:60]), default=None),
                            "last_hour_max": max((m["rss_mb"] for m in minutes[-60:]), default=None)},
              "slowest_decision_s": max((m["delay_max_s"] or 0 for m in minutes), default=None),
              "incidents": incidents}
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "incidents"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--videos", type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    run(a.videos, a.work) if a.step == "run" else report(a.work, a.out)


if __name__ == "__main__":
    main()

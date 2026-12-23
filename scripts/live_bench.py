"""Replay a video as a camera for a while and record speed, delay, dropped frames and memory.

    python scripts/live_bench.py VIDEO --minutes 10 --out docs/build/bench_NAME.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.live.config import load_live_config
from src.live.engine import Engine
from src.live.models import LiveModels
from src.live.sources import make_source
from src.live.store import IncidentStore

TARGET_PROCESS_S, TARGET_DELAY_S = 2.0, 3.0


def rss_mb() -> float:
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1024


def pct(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 3) if values else None


def on_battery() -> bool:
    return "Battery Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--models", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=30.0, help="seconds between samples")
    a = ap.parse_args()
    cfg = load_live_config()
    if a.models:
        cfg["models"] = a.models
    cfg["storage"]["folder"] = str(ROOT / "cache" / "build" / "bench" / "store")
    models = LiveModels(cfg["models"])
    tracker = models.new_tracker()
    models.warm_up(tracker)
    engine = Engine(make_source(f"file:{a.video}", loop=True), cfg, models, IncidentStore(cfg["storage"]["folder"]), tracker)
    engine.timings = {k: [] for k in engine.timings}  # keep every sample, not only the latest
    rows, windows = [], []
    engine.start()
    began = last = time.monotonic()
    before = dict(frames=0, tracked=0)
    marks = {k: 0 for k in engine.timings}
    seen_end = -1.0
    while time.monotonic() - began < a.minutes * 60:
        time.sleep(1.0)
        for d in list(engine.decisions):
            if d["end"] > seen_end:
                seen_end = d["end"]
                windows.append({k: d[k] for k in ("end", "delay_s", "people", "frames", "tracked_frames", "level")})
        now = time.monotonic()
        if now - last < a.every:
            continue
        status = engine.status()
        part = {k: v[marks[k]:] for k, v in engine.timings.items()}
        marks = {k: len(v) for k, v in engine.timings.items()}
        frames, tracked = status["counts"]["frames"], status["counts"]["tracked"]
        row = {"minute": round((now - began) / 60, 2), "state": status["state"], "rss_mb": round(rss_mb()),
               "frames_per_s": round((frames - before["frames"]) / (now - last), 1),
               "tracked_per_s": round((tracked - before["tracked"]) / (now - last), 1),
               "track_ms_p50": pct([1000 * x for x in part["track"]], 50),
               "violence_s_p95": pct(part["violence"], 95), "suspicious_s_p95": pct(part["suspicious"], 95),
               "delay_s_p50": pct(part["delay"], 50), "delay_s_p95": pct(part["delay"], 95),
               "dropped": status["dropped"], "queues": status["queues"],
               "restarts": sum(w["restarts"] for w in status["workers"].values())}
        before, last = dict(frames=frames, tracked=tracked), now
        rows.append(row)
        print(json.dumps(row), flush=True)
    status = engine.status()
    clean = engine.stop()
    t = engine.timings
    delays = [w["delay_s"] for w in windows]
    # processing time of one window: from its last frame arriving to its decision
    summary = {
        "minutes": a.minutes, "windows": len(windows), "clean_stop": clean, "on_battery": on_battery(),
        "frames": status["counts"]["frames"], "tracked": status["counts"]["tracked"],
        "dropped": status["dropped"], "skipped_windows": status["counts"]["skipped_windows"],
        "delay_s": {"p50": pct(delays, 50), "p95": pct(delays, 95), "max": pct(delays, 100)},
        "delay_s_first_and_last_fifth_p95": [pct(delays[:len(delays) // 5], 95), pct(delays[-(len(delays) // 5):], 95)],
        "track_ms": {"p50": pct([1000 * x for x in t["track"]], 50), "p95": pct([1000 * x for x in t["track"]], 95)},
        "violence_s": {"p50": pct(t["violence"], 50), "p95": pct(t["violence"], 95)},
        "suspicious_s": {"p50": pct(t["suspicious"], 50), "p95": pct(t["suspicious"], 95)},
        "rss_mb_first_last_max": [rows[0]["rss_mb"], rows[-1]["rss_mb"], max(r["rss_mb"] for r in rows)] if rows else None,
        "target_window_p95_under_2s": bool(delays) and pct(delays, 95) < TARGET_PROCESS_S,
        "target_alert_within_3s": bool(delays) and pct(delays, 100) < TARGET_DELAY_S,
    }
    Path(a.out).write_text(json.dumps({"data_source": f"{Path(a.video).name} looped, replayed in real time",
                                       "models": cfg["models"], "summary": summary, "samples": rows,
                                       "windows": windows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Replay each demo clip as a camera, in real time, and compare the alerts with file analysis.

    python scripts/live_parity.py [--out docs/build/live_parity.json]

The expected results are the file pipeline's, recorded by scripts/regression.py in docs/build/baseline/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.live.config import load_live_config
from src.live.engine import Engine
from src.live.models import LiveModels
from src.live.sources import make_source
from src.live.store import IncidentStore

CONFIGS = {"demo_new": "configs/demo_new.yaml", "demo": "configs/demo.yaml"}
SCORES = ("violence_score", "fall_score", "suspicious_score")


def categories(alerts: list) -> list:
    """The highest level each module reached. Live mode keeps one incident per event and raises its level, and it
    calls suspicious activity "Watch" where file analysis says "Potential"."""
    best: dict[str, str] = {}
    for a in alerts:
        level = "Potential" if a["level"] == "Watch" else a["level"]
        if a["module"] not in best or level == "Critical":
            best[a["module"]] = level
    return sorted(best.items())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/build/live_parity.json")
    ap.add_argument("--work", default="cache/build/live_parity")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    a = ap.parse_args()
    shutil.rmtree(ROOT / a.work, ignore_errors=True)
    rows = []
    for name in a.configs:
        cfg = load_live_config()
        cfg["models"] = CONFIGS[name]
        models = LiveModels(cfg["models"])
        for clip in sorted(p for p in (ROOT / "demo" / "clips").iterdir() if p.suffix in (".mp4", ".avi")):
            tracker = models.new_tracker()
            models.warm_up(tracker)
            store = IncidentStore(ROOT / a.work / name / clip.stem)
            engine = Engine(make_source(f"file:{clip}"), cfg, models, store, tracker)
            engine.start()
            finished = engine.wait_finished(180)
            status = engine.status()
            clean = engine.stop()
            expected = json.loads((ROOT / "docs" / "build" / "baseline" / name / f"{clip.stem}.json").read_text())
            live = [{"module": r["module"], "level": r["level"]} for r in store.recent(100)]
            windows = list(engine.decisions)
            diff = {k: max((abs(d[k] - w[k]) for d, w in zip(windows, expected["windows"]) if w[k] is not None),
                           default=0.0) for k in SCORES}
            row = {"config": name, "clip": clip.stem, "file_alerts": categories(expected["alerts"]),
                   "live_alerts": categories(live), "same_category": categories(expected["alerts"]) == categories(live),
                   "windows_file": len(expected["windows"]), "windows_live": len(windows),
                   "max_score_difference": {k: round(float(v), 4) for k, v in diff.items()},
                   "frames": status["counts"]["frames"], "tracked_frames": status["counts"]["tracked"],
                   "max_delay_s": round(max((d["delay_s"] for d in windows), default=0.0), 2),
                   "finished": finished, "clean_stop": clean,
                   "worker_restarts": sum(w["restarts"] for w in status["workers"].values()),
                   "evidence": [sorted(r["evidence"]) for r in store.recent(100)]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    Path(ROOT / a.out).write_text(json.dumps({"data_source": "demo/clips replayed in real time", "rows": rows}, indent=1))
    print(f"{sum(r['same_category'] for r in rows)}/{len(rows)} clips give the same category as file analysis")


if __name__ == "__main__":
    main()

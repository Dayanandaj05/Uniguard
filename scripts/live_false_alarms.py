"""False alarms per hour of the live engine on normal footage.

Each video is replayed as a camera in real time (`scripts/live.py --no-ui`), one after another, and the
incidents it raised are counted. The footage is assumed to contain no real event, so every incident counts
as a false alarm. Videos already measured are skipped, so an interrupted run can be started again.

    python scripts/live_false_alarms.py --videos cache/normal/meva --work cache/build/meva_demo_new \
        --models configs/demo_new.yaml --out docs/build/false_alarms_demo_new.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def seconds_of(video: Path) -> float:
    cap = cv2.VideoCapture(str(video))
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return frames / fps if fps else 0.0


def summarise(runs: list[dict]) -> dict:
    """Incident counts and rates over all measured videos."""
    hours = sum(r["seconds"] for r in runs) / 3600
    counts = Counter((i["module"], i["level"]) for r in runs for i in r["incidents"])
    return {"hours": round(hours, 3), "videos": len(runs),
            "incidents": [{"module": m, "level": lv, "count": n, "per_hour": round(n / hours, 2)}
                          for (m, lv), n in sorted(counts.items())]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--work", required=True, help="folder for the per-video logs and evidence")
    ap.add_argument("--models", default="configs/demo_new.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    runs = []
    for video in sorted(Path(a.videos).glob("*.avi")):
        summary = work / f"{video.stem}.json"
        if not summary.exists():
            print(f"replaying {video.name}", flush=True)
            subprocess.run([sys.executable, str(ROOT / "scripts" / "live.py"), "--source", f"file:{video}",
                            "--models", a.models, "--out", str(work / video.stem), "--no-ui",
                            "--summary", str(summary)], check=True)
        got = json.loads(summary.read_text())
        status = got["status"]
        runs.append({"video": video.name, "seconds": round(seconds_of(video), 1),
                     "windows": status["counts"]["windows"], "skipped_windows": status["counts"]["skipped_windows"],
                     "dropped": status["dropped"],
                     "incidents": [{k: i[k] for k in ("module", "level", "category", "peak_score", "stream_start",
                                                      "stream_end", "person")} for i in got["incidents"]]})
        result = {"data_source": f"{a.videos} (normal footage, not hand-checked), replayed in real time",
                  "models": a.models, "total": summarise(runs), "runs": runs}
        Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(summarise(runs), indent=1))


if __name__ == "__main__":
    main()

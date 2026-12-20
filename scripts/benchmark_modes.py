"""Speed and robustness of every pipeline mode on the same clips (for the report; no accuracy claims).

    python scripts/benchmark_modes.py
Runs scripts/run_pipeline.py once per clip and mode (default, CLIP ensemble, accurate falls, VideoMAE high accuracy), records
wall time, status, frames and alerts. Clips: our RWF validation clips and distress tuning clips (no test data). Writes
outputs/experiments/<date>_modes_benchmark/summary.json. Run folders go to a temporary directory and are deleted.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2

MODES = {"default": [], "clip_ensemble": ["--violence-model", "ensemble"], "accurate_falls": ["--accurate-falls"],
         "high_accuracy": ["--high-accuracy"]}


def clips() -> list[Path]:
    root = Path("cache/pack_val/rwf_val_clips/train")
    rwf = sorted((root / "Fight").glob("*"))[:2] + sorted((root / "NonFight").glob("*"))[:1]
    distress = sorted(Path("cache/distress/clips/tuning").glob("*fall*.mp4"))[:2] + \
        sorted(Path("cache/distress/clips/tuning").glob("*normal*.mp4"))[:1]
    return rwf + distress


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--tag", default="modes_benchmark")
    a = ap.parse_args()
    modes = {m: MODES[m] for m in a.modes}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for clip in clips():
            cap = cv2.VideoCapture(str(clip))
            frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
            size = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
            cap.release()
            for mode, flags in modes.items():
                out = Path(tmp) / f"{clip.stem}_{mode}"
                t0 = time.perf_counter()
                done = subprocess.run([sys.executable, "-W", "ignore", "scripts/run_pipeline.py", str(clip), "--out", str(out),
                                       *flags], capture_output=True, text=True)
                wall = time.perf_counter() - t0
                log = json.loads((out / "run_log.json").read_text()) if (out / "run_log.json").is_file() else {}
                alerts = json.loads((out / "alerts.json").read_text())["alerts"] if (out / "alerts.json").is_file() else []
                rows.append({"clip": clip.name, "size": size, "frames": frames, "video_s": round(frames / fps, 1), "mode": mode,
                             "status": log.get("status", "error"), "returncode": done.returncode, "wall_s": round(wall, 1),
                             "fps_processed": round(frames / wall, 2), "stages_s": log.get("stages_s"),
                             "alerts": [f"{a['module']}:{a['level']}" for a in alerts],
                             "error": done.stderr.strip().splitlines()[-1][:200] if done.returncode else None})
                print(json.dumps(rows[-1]), flush=True)
    summary = {}
    for mode in modes:
        r = [x for x in rows if x["mode"] == mode]
        ok = [x for x in r if x["status"] == "ok"]
        summary[mode] = {"runs": len(r), "ok": len(ok),
                         "mean_fps_processed": round(sum(x["fps_processed"] for x in ok) / max(len(ok), 1), 2)}
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_{a.tag}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({
        "data_source": "3 RWF-2000 validation clips (our split) + 3 distress tuning clips; MacBook Air M4; wall time includes model "
                       "loading (a few seconds per run), so long videos run faster than these numbers", "summary": summary,
        "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Run the six demo clips and record, or compare, their window scores and alerts.

    python scripts/regression.py run --out docs/build/baseline
    python scripts/regression.py compare docs/build/baseline cache/build/after_stage0

`run` calls scripts/run_pipeline.py once per clip and config (a fresh process, as the demo does). Only numbers
are written to --out; videos and evidence stay under cache/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"demo_new": "configs/demo_new.yaml", "demo": "configs/demo.yaml"}
SCORES = ("violence_score", "fall_score", "suspicious_score")
TOLERANCE = 0.005  # MPS and CPU kernels are not bit-exact between runs


def summarise(result: dict) -> dict:
    """The comparable part of an alerts.json: no paths, no video."""
    return {
        "windows": [{k: w.get(k) for k in ("start_frame", "end_frame", "level", *SCORES)} for w in result["windows"]],
        "alerts": [{k: a.get(k) for k in ("module", "category", "level", "timestamp", "track_id")}
                   for a in result["alerts"]],
    }


def compare(old: dict, new: dict, tolerance: float = TOLERANCE) -> list[str]:
    """Human-readable differences between two summaries."""
    out = []
    if len(old["windows"]) != len(new["windows"]):
        out.append(f"window count {len(old['windows'])} -> {len(new['windows'])}")
    for i, (a, b) in enumerate(zip(old["windows"], new["windows"])):
        for k in a:
            x, y = a[k], b.get(k)
            if isinstance(x, float) and isinstance(y, float):
                if abs(x - y) > tolerance:
                    out.append(f"window {i} {k} {x:.4f} -> {y:.4f}")
            elif x != y:
                out.append(f"window {i} {k} {x} -> {y}")
    key = lambda a: (a["timestamp"], a["module"], a["level"], str(a["track_id"]))
    for gone in sorted({key(a) for a in old["alerts"]} - {key(a) for a in new["alerts"]}):
        out.append(f"alert removed: {gone}")
    for added in sorted({key(a) for a in new["alerts"]} - {key(a) for a in old["alerts"]}):
        out.append(f"alert added: {added}")
    return out


def run(out: Path, work: Path, configs: dict[str, str]) -> None:
    clips = sorted(p for p in (ROOT / "demo" / "clips").iterdir() if p.suffix in (".mp4", ".avi"))
    for name, config in configs.items():
        for clip in clips:
            folder = work / name / clip.stem
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "stdout.log").open("w") as log:
                subprocess.run([sys.executable, "scripts/run_pipeline.py", str(clip), "--config", config,
                                "--out", str(folder)], cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
            result = json.loads((folder / "alerts.json").read_text())
            run_log = json.loads((folder / "run_log.json").read_text())
            summary = summarise(result) | {"data_source": f"demo/clips/{clip.name}", "config": config,
                                           "thresholds": run_log["thresholds"], "total_s": run_log["total_s"],
                                           "stages_s": run_log["stages_s"]}
            (out / name).mkdir(parents=True, exist_ok=True)
            (out / name / f"{clip.stem}.json").write_text(json.dumps(summary, indent=1))
            print(f"{name} {clip.stem}: {len(summary['alerts'])} alerts, {run_log['total_s']} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--work", type=Path, default=ROOT / "cache" / "build" / "regression")
    r.add_argument("--configs", nargs="+", type=Path, help="model files to run instead of demo_new and demo")
    c = sub.add_parser("compare")
    c.add_argument("old", type=Path)
    c.add_argument("new", type=Path)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.out, a.work, {p.stem: str(p) for p in a.configs} if a.configs else CONFIGS)
        return
    total = 0
    for old in sorted(a.old.glob("*/*.json")):
        new = a.new / old.parent.name / old.name
        diffs = ["missing in new run"] if not new.is_file() else \
            compare(json.loads(old.read_text()), json.loads(new.read_text()))
        total += len(diffs)
        print(f"{old.parent.name}/{old.stem}: " + ("same" if not diffs else ""))
        for d in diffs:
            print(f"    {d}")
    print(f"{total} difference(s)")


if __name__ == "__main__":
    main()

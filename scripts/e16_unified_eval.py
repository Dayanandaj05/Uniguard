"""E16: unified evaluation of the whole pipeline (rule and design in docs/IMPROVE_PLAN.md; evaluation only).

    python scripts/e16_unified_eval.py run        # every clip through scripts/run_pipeline.py (resumable; about 2.5 h)
    python scripts/e16_unified_eval.py evaluate   # tables -> outputs/experiments/<date>_e16_unified/summary.json

Clips: our RWF validation split (145 fights, 111 non-fights) and GMDCSA24 held-out subjects 1 and 4 (33 falls, 36 normal).
MEVA normal footage is replayed from cached tracks and scores through the real alert code (`analyse`), with each system's
thresholds. The RWF test set is not read. Only alerts.json and run_log.json are kept per run (disk is tight).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
WORK = ROOT / "cache" / "e16"
SYSTEMS = {"default_standard": ["--preset", "standard"],
           "default_strict": ["--preset", "strict"],
           "vit_standard": ["--preset", "standard", "--violence-model", "vit"]}
MODULES = ("Violence", "Distress", "Suspicious activity")
EXPECTED = {"fight": "Violence", "fall": "Distress", "normal": None}


def clips() -> list[tuple[str, str, Path]]:
    """(dataset, true category, path) for every evaluation clip."""
    out = []
    val = ROOT / "cache" / "pack_val" / "rwf_val_clips" / "train"
    for folder, cat in (("Fight", "fight"), ("NonFight", "normal")):
        out += [("rwf_val", cat, p) for p in sorted((val / folder).iterdir()) if p.suffix.lower() in (".avi", ".mp4")]
    with open(ROOT / "cache" / "distress" / "clips" / "manifest.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "test":
                out.append(("gmdcsa24_heldout", "fall" if r["label"] == "1" else "normal", ROOT / "cache/distress/clips" / r["clip"]))
    return out


def run() -> None:
    """Run every clip through the real pipeline for every system; skip runs already done."""
    items = clips()
    total, done, t0 = len(items) * len(SYSTEMS), 0, time.time()
    for system, flags in SYSTEMS.items():
        for dataset, cat, path in items:
            out = WORK / system / dataset / path.stem
            done += 1
            if (out / "alerts.json").is_file() or (out / "failed.txt").is_file():
                continue
            out.mkdir(parents=True, exist_ok=True)
            r = subprocess.run([sys.executable, "-W", "ignore", "scripts/run_pipeline.py", str(path), "--out", str(out), *flags],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                (out / "failed.txt").write_text(r.stderr[-3000:])
            for heavy in ("annotated.mp4", "evidence"):
                p = out / heavy
                shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
            print(f"[{done}/{total}] {system} {dataset} {path.stem[:40]} rc={r.returncode} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)


def meva(system: str) -> dict:
    """Replay MEVA normal footage through the real alert code with this system's thresholds."""
    import joblib
    import torch
    from replay_alarms import Cached
    from run_pipeline import alert_config, apply_preset
    from src.app.pipeline import analyse

    preset = "strict" if system.endswith("strict") else "standard"
    threshold = float(torch.load(ROOT / "weights/person_crime.pt", map_location="cpu", weights_only=True)["threshold"])
    alerts, hours = {m: 0 for m in MODULES}, 0.0
    for f in sorted((ROOT / "cache/alarms/meva").glob("*.json")):
        c = json.loads(f.read_text())
        sus = Cached(c["people"], threshold, c["fps"], c["num_frames"])
        cfg, fall = apply_preset(preset, alert_config(), joblib.load(ROOT / "cache/fall/fall_classifier.joblib"), sus)
        scores = c["cata"]
        if system.startswith("vit"):
            vit = json.loads((ROOT / "configs/vit_cata.json").read_text())[preset]
            cfg = replace(cfg, t1_potential=vit["t1_potential"], t2_critical=vit["t2_critical"],
                          release_threshold=vit["t1_potential"] * 2 / 3)
            v = json.loads((ROOT / "cache/alarms_clipft/meva" / f.name).read_text())
            scores = v.get("score", v.get("dino"))
        res = analyse(c, violence=lambda i, s=scores: (s[i], None), alert_cfg=cfg, fall_model=fall, suspicious=sus)
        for a in res["alerts"]:
            alerts[a["module"]] = alerts.get(a["module"], 0) + 1
        hours += c["num_frames"] / c["fps"] / 3600
    return {"hours": hours, "alerts": alerts, "alerts_per_hour": {m: n / hours for m, n in alerts.items()},
            "total_per_hour": sum(alerts.values()) / hours}


def evaluate() -> None:
    """Clip-level tables per system, dataset and true category."""
    items = clips()
    report: dict = {"data_source": "E16: our RWF validation split (threshold-picking data, so optimistic), GMDCSA24 held-out "
                                   "subjects 1 and 4, MEVA normal footage (replayed); RWF test not read",
                    "rule": "evaluation only, docs/IMPROVE_PLAN.md E16", "systems": {}}
    for system in SYSTEMS:
        groups: dict = {}
        failed = 0
        for dataset, cat, path in items:
            out = WORK / system / dataset / path.stem
            if not (out / "alerts.json").is_file():
                failed += 1
                continue
            mods = {a.get("module") for a in json.loads((out / "alerts.json").read_text())["alerts"]}
            groups.setdefault(f"{dataset} / {cat}", []).append(mods)
        table = {}
        for key, rows in groups.items():
            cat = key.split(" / ")[1]
            right = EXPECTED[cat]
            n = len(rows)
            entry = {"clips": n,
                     "any_alert": sum(bool(m) for m in rows) / n,
                     "by_module": {m: sum(m in r for r in rows) / n for m in MODULES},
                     "no_alert": sum(not m for m in rows) / n}
            if right:
                entry["correct_module"] = sum(right in r for r in rows) / n
                entry["correct_only"] = sum(r == {right} for r in rows) / n
                entry["wrong_module"] = sum(bool(r - {right}) for r in rows) / n
            table[key] = entry
        report["systems"][system] = {"clips": table, "runs_missing_or_failed": failed, "meva": meva(system)}
    out = ROOT / "outputs" / "experiments" / f"{date.today()}_e16_unified"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    for system, s in report["systems"].items():
        print(f"\n== {system} (missing {s['runs_missing_or_failed']})")
        for key, e in s["clips"].items():
            extra = (f" correct {e['correct_module']:.0%}, correct only {e['correct_only']:.0%}, wrong module "
                     f"{e['wrong_module']:.0%}," if "correct_module" in e else "")
            print(f"  {key:28s} n={e['clips']:3d}{extra} any alert {e['any_alert']:.0%}, by module "
                  + ", ".join(f"{m} {v:.0%}" for m, v in e["by_module"].items()))
        print(f"  MEVA {s['meva']['hours']:.2f} h: " + ", ".join(f"{m} {v}" for m, v in s["meva"]["alerts"].items())
              + f" ({s['meva']['total_per_hour']:.1f} per hour)")
    print("wrote", out / "summary.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["run", "evaluate"])
    {"run": run, "evaluate": evaluate}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()

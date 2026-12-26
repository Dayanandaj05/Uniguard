"""Score HARE or OOPS once with the frozen fall models (docs/build/PREREG_FINAL.md), from the Kaggle job's output.

    python scripts/mission_locked_falls.py hare --data cache/kaggle_runs/m-hare/out --out outputs/mission/locked_hare.json
    python scripts/mission_locked_falls.py oops --data cache/kaggle_runs/m-oops/out --out outputs/mission/locked_oops.json

A clip is flagged when any person in any 5 s window reaches the threshold, as the app would alert. An existing --out
is refused, so a set is not scored twice by accident.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from night_locked import rates  # noqa: E402
from src.person.fall_classifier import load_fall_model  # noqa: E402

CONFIG = yaml.safe_load((ROOT / "configs/demo_falls_video.yaml").read_text())
TH = CONFIG["thresholds"]


def oops_truth() -> dict[str, tuple[int, str]]:
    marks: dict[str, set] = {}
    with (ROOT / "cache/omnifall/OOPS.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            marks.setdefault(r["path"], set()).add(r["label"])
    return {k: (int("1" in v), "fall" if "1" in v else "no fall") for k, v in marks.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=["hare", "oops"])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: this set has been scored.")
    rows = [json.loads(x) for p in sorted(a.data.glob(f"{a.set}_*.jsonl")) for x in p.read_text().splitlines()]
    notes = [json.loads(p.read_text()) for p in sorted(a.data.glob(f"{a.set}_*_done.json"))]
    forest = load_fall_model(ROOT / CONFIG["weights"]["fall"])["model"]
    truth = oops_truth() if a.set == "oops" else None
    y, kinds, light, live, video = [], [], [], [], []
    for r in rows:
        if truth is None:  # HARE/<DAY|NIGHT>/<FALL|WALK|SIT|NGU|NGD>/clip
            _, when, kind, _ = r["clip"].split("/")
            label = int(kind == "FALL")
        elif r["clip"] in truth:
            (label, kind), when = truth[r["clip"]], "-"
        else:
            continue
        y.append(label)
        kinds.append(kind)
        light.append(when)
        live.append(max(forest.predict_proba(np.array(r["features"]))[:, 1]) if r["features"] else 0.0)
        video.append(r["video"])
    y, kinds, light = np.array(y), np.array(kinds), np.array(light)
    out = {"data_source": notes[0]["data_source"], "scored": len(y), "planned": sum(n["planned"] for n in notes),
           "failed": [f for n in notes for f in n["failed"]], "models": {}}
    for name, s, t in (("live (keypoint forest)", np.array(live), TH["fall"]),
                       ("optional (video model)", np.array(video), TH["fall_video"])):
        hit = (s >= t).astype(int)
        out["models"][name] = dict(
            rates(y, hit), threshold=t,
            flagged_by_class={k: {"clips": int((kinds == k).sum()), "flagged": float(hit[kinds == k].mean())}
                              for k in sorted(set(kinds))},
            by_light={w: rates(y[light == w], hit[light == w]) for w in sorted(set(light))} if truth is None else None)
    out["scores"] = [{"clip": r["clip"], "live": round(float(p), 4), "video": round(float(q), 4)}
                     for r, p, q in zip([r for r in rows if truth is None or r["clip"] in truth], live, video)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("scores", "failed")}, indent=1), len(out["failed"]), "failed")


if __name__ == "__main__":
    main()

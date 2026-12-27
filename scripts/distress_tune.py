"""Distress signs on TUNING data only: how often each fires where it should, and where it should not.

    python scripts/distress_tune.py meva                 # 32 normal videos (2.7 h), saved tracks, no movement data
    python scripts/distress_tune.py mcad                 # labelled clips: 10 people, 3 cameras
    python scripts/distress_tune.py falls                # URFD and GMDCSA24 tuning subjects: lying still after a fall

Writes outputs/distress/tune_<set>.json. Nothing here opens cache/distress_sprint/locked.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.person.signs import SIGNS, Settings, follow  # noqa: E402

TUNE, OUT = ROOT / "cache/distress_sprint/tune", ROOT / "outputs/distress"
MEVA = [ROOT / f"cache/kaggle_runs/night-kp-{d}/out" for d in ("meva-train", "meva-dev2")]


def load(path: Path) -> dict:
    """A clip with boxes and movement. The older MEVA files hold body points only: the box is drawn around them, and
    everybody counts as motionless, the worst case for `down`."""
    z = dict(np.load(path))
    if "boxes" in z:
        return z
    k = z["tracks"].astype(np.float32)
    seen = k[..., 2] > 0.3
    x, y = np.where(seen, k[..., 0], np.nan), np.where(seen, k[..., 1], np.nan)
    enough = seen.sum(-1) >= 4
    boxes = np.full((*k.shape[:2], 4), np.nan, np.float32)
    if enough.any():
        x, y = x[enough], y[enough]
        x0, x1, y0, y1 = np.nanmin(x, 1), np.nanmax(x, 1), np.nanmin(y, 1), np.nanmax(y, 1)
        pad = 0.08 * np.maximum(x1 - x0, y1 - y0)
        boxes[enough] = np.stack([x0 - pad, y0 - 2 * pad, x1 + pad, y1 + pad], 1)
    return {"tracks": k, "boxes": boxes, "motion": np.zeros(k.shape[:2], np.float32), "fps": z["fps"],
            "size": np.array([1920, 1080])}


def longest(job: tuple[Path, Settings]) -> dict:
    """The longest time every sign lasted for anybody in the clip, and each separate event of 1 s or more."""
    path, cfg = job
    clip = load(path)
    every = max(1, round(float(clip["fps"]) / 10))
    best, events, live = {s: 0.0 for s in SIGNS}, [], {}

    def look(monitor, t):
        now = {(id(p), s): (p.status[s]["seconds"], p.status[s]["how"], p.box.round().tolist(), p.ids[-1])
               for p in monitor.people for s in p.status if p.status[s]["seconds"] >= 1.0}
        for (who, s), v in now.items():
            best[s] = max(best[s], v[0])
        for key in [k for k in live if k not in now]:
            events.append(live.pop(key))
        for key, v in now.items():
            live[key] = {"sign": key[1], "seconds": round(v[0], 2), "how": v[1], "end": round(t, 2), "box": v[2], "id": v[3]}

    follow(clip, cfg, look, every)
    return {"clip": path.stem, "source": path.parent.parent.name, "minutes": clip["boxes"].shape[1] / float(clip["fps"]) / 60,
            "best": best, "events": events + list(live.values()), "label": int(clip.get("label", -1))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=("meva", "mcad", "falls", "kth"))
    a = ap.parse_args()
    files = [f for d in MEVA for f in sorted(d.glob("*.npz"))] if a.set == "meva" else sorted((TUNE / a.set).glob("*.npz"))
    cfg = Settings()
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(longest, [(f, cfg) for f in files]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tune_{a.set}.json").write_text(json.dumps({"data_source": f"tuning set {a.set}", "clips": rows}))
    print(len(rows), "clips", round(sum(r["minutes"] for r in rows) / 60, 2), "h")
    if a.set == "mcad":
        for sign in SIGNS:
            print(sign)
            for act in range(1, 19):
                v = np.array([r["best"][sign] for r in rows if f"_A{act:02d}_" in r["clip"]])
                if len(v):
                    print(f"  A{act:02d} n={len(v)}", {s: round(float((v >= s).mean()), 2) for s in (1, 1.5, 2, 2.5, 3, 4)})
        return
    for sign in SIGNS:
        for label in sorted({r["label"] for r in rows}):
            v = [e["seconds"] for r in rows if r["label"] == label for e in r["events"] if e["sign"] == sign]
            print(sign, "label", label, {s: sum(x >= s for x in v) for s in (1, 2, 3, 5, 8, 10, 15, 20, 30)})


if __name__ == "__main__":
    main()

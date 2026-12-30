"""A known bug: an arm first seen at middle height is never counted, so whether a wave alerts depends on when it starts.

`signs.Lifts` measures the first swing from where the hand happened to be. From the middle, neither direction is ever
`cfg.lift` away. The fix measures the first swing between the lowest and highest places seen so far.

Rule, set before running. Each KTH tuning waving clip is started at 10 different moments (the first 0, 6, ... 54 frames
cut off). The fix is adopted only if: more of those 320 starts alert than now; and no more alerts, per set, on the KTH
tuning clips of other actions, the MCAD tuning clips without waving, the tuning fall clips, and the normal tuning
footage (MEVA night-kp-meva-train and -dev2). The locked sets are not touched.

    python scripts/lifts_fix.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distress_tune import load  # noqa: E402
from src.person import signs  # noqa: E402

OUT = ROOT / "outputs/cycles/lifts_fix.json"
TUNE = ROOT / "cache/distress_sprint/tune"


class Fixed(signs.Lifts):
    def __init__(self) -> None:
        super().__init__()
        self.low = self.high = None

    def update(self, t, place, upright, cfg):
        if self.way == 0 and place is not None and place[2] >= cfg.sure and upright:
            y = place[1]
            self.low = y if self.low is None else min(self.low, y)
            self.high = y if self.high is None else max(self.high, y)
            if self.high - self.low >= cfg.lift:
                self.way, self.extreme = (1 if y >= (self.low + self.high) / 2 else -1), y
                self.top = max(self.top, self.high)
                return self._seconds(cfg)
        return super().update(t, place, upright, cfg)


def alerted(clip: dict, skip: int) -> bool:
    cut = dict(clip, boxes=clip["boxes"][:, skip:], tracks=clip["tracks"][:, skip:], motion=clip["motion"][:, skip:])
    every, hit = max(1, round(float(clip["fps"]) / 10)), []
    signs.follow(cut, signs.Settings(), lambda m, t: hit.extend(
        1 for r in m.report() if "help" in r["signs"] and r["level"] != "Watch"), every)
    return bool(hit)


def measure() -> dict[str, list[int]]:
    kth = sorted((TUNE / "kth").glob("*.npz"))
    sets = {"kth_other": [p for p in kth if "handwaving" not in p.name],
            "mcad_no_wave": [p for p in sorted((TUNE / "mcad").glob("*.npz")) if "_A02_" not in p.name],
            "falls": sorted((TUNE / "falls").glob("*.npz")),
            "normal": sorted((ROOT / "cache/kaggle_runs").glob("night-kp-meva-train/out/*.npz"))
            + sorted((ROOT / "cache/kaggle_runs").glob("night-kp-meva-dev2/out/*.npz"))}
    waving = [load(p) for p in kth if "handwaving" in p.name]
    out = {"waving_starts": [sum(alerted(c, s) for c in waving for s in range(0, 60, 6)), 10 * len(waving)]}
    for name, files in sets.items():
        out[name] = [sum(alerted(load(p), 0) for p in files), len(files)]
        print(name, out[name], flush=True)
    return out


def main() -> None:
    original = signs.Lifts
    now = measure()
    signs.Lifts = Fixed
    fixed = measure()
    signs.Lifts = original
    passes = fixed["waving_starts"][0] > now["waving_starts"][0] and all(
        fixed[k][0] <= now[k][0] for k in now if k != "waving_starts")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"data_source": "distress tuning tracks (KTH 1-8, MCAD tune, staged falls, MEVA train/dev2)",
                               "now": now, "fixed": fixed, "passes": passes}, indent=1))
    print(json.dumps({"now": now, "fixed": fixed, "passes": passes}))


if __name__ == "__main__":
    main()

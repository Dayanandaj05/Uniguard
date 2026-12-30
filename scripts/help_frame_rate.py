"""Does calling-for-help still work when fewer frames get tracked (a busy computer)?

Saved tracks of the KTH tuning people 1 to 8 (never the locked people), replayed through the live sign rules keeping
every Nth frame. Waving should alert; the other actions should not.

    python scripts/help_frame_rate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distress_tune import load  # noqa: E402
from src.person.signs import Settings, follow  # noqa: E402

OUT = ROOT / "outputs/cycles/help_frame_rate.json"


def alerted(clip: dict, every: int) -> bool:
    hit = []
    follow(clip, Settings(), lambda m, t: hit.extend(r for r in m.report() if "help" in r["signs"] and r["level"] != "Watch"), every)
    return bool(hit)


def main() -> None:
    files = sorted((ROOT / "cache/distress_sprint/tune/kth").glob("*.npz"))
    waving = [load(p) for p in files if "handwaving" in p.name]
    others = [load(p) for p in files if "handwaving" not in p.name]
    rows = []
    for every in (1, 2, 3, 4, 6):
        rows.append({"every": every, "frames_per_second": round(float(waving[0]["fps"]) / every, 1),
                     "waving_alerted": sum(alerted(c, every) for c in waving), "waving": len(waving),
                     "others_alerted": sum(alerted(c, every) for c in others), "others": len(others)})
        print(rows[-1], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"data_source": "KTH tuning people 1-8, saved tracks, every Nth frame kept", "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

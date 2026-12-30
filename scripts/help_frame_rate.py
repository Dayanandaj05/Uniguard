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


def alerted(clip: dict, every: int) -> "float | None":
    """Seconds into the clip at the first calling-for-help alert, or None."""
    hit: list[float] = []
    follow(clip, Settings(), lambda m, t: hit.extend(
        t for r in m.report() if "help" in r["signs"] and r["level"] != "Watch"), every)
    return hit[0] if hit else None


def main() -> None:
    files = sorted((ROOT / "cache/distress_sprint/tune/kth").glob("*.npz"))
    waving = [load(p) for p in files if "handwaving" in p.name]
    others = [load(p) for p in files if "handwaving" not in p.name]
    rows = []
    for every in (1, 2, 3, 4, 6):
        at = [alerted(c, every) for c in waving]
        times = sorted(t for t in at if t is not None)
        rows.append({"every": every, "frames_per_second": round(float(waving[0]["fps"]) / every, 1),
                     "waving_alerted": len(times), "waving": len(waving),
                     "alert_after_s": {"median": round(times[len(times) // 2], 1), "slowest": round(times[-1], 1)},
                     "others_alerted": sum(alerted(c, every) is not None for c in others), "others": len(others)})
        print(rows[-1], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"data_source": "KTH tuning people 1-8, saved tracks, every Nth frame kept", "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

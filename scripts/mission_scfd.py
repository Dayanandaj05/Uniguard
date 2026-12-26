"""Surveillance Camera Fight: the one allowed regression read of the retrained violence model (PREREG_FINAL.md).

    python scripts/mission_scfd.py --data cache/locked/scfd --out outputs/mission/regression_scfd.json

Same scorer as the first read (scripts/night_locked.py), with the thresholds of configs/demo_mission.yaml. The clips the
first read flagged as look-alikes of RWF-2000 training clips are also left out in a second row.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import night_locked  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: this set has been scored.")
    night_locked.CONFIG = yaml.safe_load((ROOT / "configs/demo_mission.yaml").read_text())
    night_locked.TH = night_locked.CONFIG["thresholds"]
    out = night_locked.violence(a.data)
    out["models"]["VideoMAE (demo-mission)"] = out["models"].pop("VideoMAE (demo-new)")
    same = set(json.loads((ROOT / "outputs/experiments/2026-12-25_locked/scfd_duplicates.json").read_text())["flagged_clips"])
    rows = [r for r in out["scores"] if r["clip"] not in same]
    y, s = np.array([r["label"] for r in rows]), np.array([r["videomae"] for r in rows])
    out["without_lookalikes"] = {level: night_locked.rates(y, (s >= night_locked.TH[key]).astype(int)) for level, key in
                                 (("potential", "violence_potential"), ("critical", "violence_critical"))}
    out["note"] = "second read of this set, first read of this model"
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "scores"}, indent=1))


if __name__ == "__main__":
    main()

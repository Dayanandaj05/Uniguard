"""Do the six demo clips still give the same violence and fall results? Compares with docs/build/fall_switch/demo_final/.

    python scripts/distress_regress.py           # GPU, about two minutes; writes outputs/distress/regress.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEFORE, OUT = ROOT / "docs/build/fall_switch/demo_final", ROOT / "outputs/distress/regress"


def main() -> None:
    rows, same = {}, True
    for clip in sorted((ROOT / "demo/clips").iterdir()):
        folder = OUT / clip.stem
        subprocess.run([sys.executable, "scripts/run_pipeline.py", str(clip), "--out", str(folder), "--config",
                        "configs/demo_final.yaml"], cwd=ROOT, check=True, capture_output=True)
        old, new = (json.loads(p.read_text()) for p in (BEFORE / f"{clip.stem}.json", folder / "alerts.json"))
        change = max((abs((a.get(k) or 0.0) - (b.get(k) or 0.0)) for a, b in zip(old["windows"], new["windows"])
                      for k in ("violence_score", "fall_score")), default=0.0)
        alerts = [[(a["module"], a["level"], a["timestamp"]) for a in d["alerts"]] for d in (old, new)]
        rows[clip.stem] = {"max_score_change": change, "windows": [len(old["windows"]), len(new["windows"])],
                           "gone": [a for a in alerts[0] if a not in alerts[1]], "added": [a for a in alerts[1] if a not in alerts[0]]}
        same &= change < 1e-3 and len(old["windows"]) == len(new["windows"])
        print(clip.stem, rows[clip.stem], flush=True)
    (ROOT / "outputs/distress/regress.json").write_text(json.dumps(
        {"data_source": "six demo clips, configs/demo_final.yaml", "scores_unchanged": same, "clips": rows}, indent=1))
    print("violence and fall scores unchanged:", same)


if __name__ == "__main__":
    main()

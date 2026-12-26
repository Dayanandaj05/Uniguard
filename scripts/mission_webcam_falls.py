"""What webcam-like picture quality costs the frozen fall detector (Sprint 8, follow-up of mission_webcam_quality.py).

    python scripts/mission_webcam_falls.py --out outputs/mission/webcam_falls.json

40 clips drawn with seed 42 from the tuning clips: 20 falls, 20 normal. Each is analysed as it is and as the webcam-like copy
(same degradation), with the frozen config. The fall model was trained on these clips, so the absolute figures are too good;
only the difference between the two columns means something. Written and committed before its first run; nothing is tuned.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from mission_locked_parity import CONFIG, SEED  # noqa: E402
from mission_webcam_quality import webcam_copy  # noqa: E402


def fall_alert(video: Path, out: Path) -> tuple[bool, float]:
    """(a Distress alert was raised, highest fall score) from file analysis."""
    subprocess.run([sys.executable, "scripts/run_pipeline.py", str(video), "--out", str(out), "--config", CONFIG],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r = json.loads(next(out.rglob("alerts.json")).read_text())
    return any(a["module"] == "Distress" for a in r["alerts"]), max((w["fall_score"] or 0 for w in r["windows"]), default=0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--work", type=Path, default=ROOT / "cache/mission/webcam_falls")
    a = ap.parse_args()
    table = [r for r in csv.DictReader((ROOT / "cache/distress/clips/manifest.csv").open()) if r["split"] == "tuning"]
    draw, rows = random.Random(SEED), []
    for label in ("fall", "normal"):
        for r in draw.sample(sorted((r for r in table if (r["category"] == "fall") == (label == "fall")), key=lambda r: r["clip"]), 20):
            video = ROOT / "cache/distress/clips" / r["clip"]
            work = a.work / video.stem
            work.mkdir(parents=True, exist_ok=True)
            saved = work / "row.json"
            if not saved.is_file():
                webcam_copy(video, work / "copy.avi")
                saved.write_text(json.dumps({"clip": video.stem, "label": label, "original": fall_alert(video, work / "o"),
                                             "copy": fall_alert(work / "copy.avi", work / "c")}))
            rows.append(json.loads(saved.read_text()))
            print(json.dumps(rows[-1]), flush=True)
    out = {"data_source": "40 tuning clips (UR Fall, GMDCSA24), as they are and as webcam-like copies; file analysis, frozen config",
           **{f"{label}_clips_with_a_distress_alert": {k: sum(r[k][0] for r in rows if r["label"] == label) for k in ("original", "copy")}
              for label in ("fall", "normal")}, "clips_per_label": 20, "rows": rows}
    a.out.write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()

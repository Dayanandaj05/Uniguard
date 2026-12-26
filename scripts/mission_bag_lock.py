"""LOCKED: object left / removed on CAVIAR's five bag and box clips, once (docs/build/PREREG_FINAL.md).

    python scripts/mission_bag_lock.py --videos cache/mission/caviar/inria --out outputs/mission/locked_bags.json

Truth: the first and last frame the dataset's annotators labelled "leaving object". A "left" alert counts from the first
of those frames plus the waiting time (minus 2 s); a "removed" alert is expected only in LeftBag_PickedUp, later than
that. LeftBag_BehindChair has no such label: its alerts are listed, not scored.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rules.engine import BehaviourRules  # noqa: E402
from src.rules.zones import validate  # noqa: E402

HOLD_S, FPS, EVERY = 10.0, 25.0, 2
CLIPS = ("LeftBag", "LeftBag_AtChair", "LeftBag_BehindChair", "LeftBag_PickedUp", "LeftBox")


def leaving(xml: Path) -> tuple[float, float] | None:
    """(first, last) second labelled "leaving object"."""
    at = [int(f.get("number")) / FPS for f in ET.parse(xml).getroot().iter("frame")
          if any((c.text or "").strip() == "leaving object" for c in f.iter())]  # the label is a role
    return (min(at), max(at)) if at else None


def alerts(video: Path, zones: list) -> tuple[list[dict], float]:
    from src.frontend.tracks import deepsort_tracker, yolo_pose_detector
    from src.live.tracklog import step_tracker

    rules = BehaviourRules(validate({"zones": zones, "movers": True, "left_object_s": HOLD_S, "removed_object_s": HOLD_S}))
    detector, tracker = yolo_pose_detector(str(ROOT / "weights/yolov8n-pose.pt"), "mps"), deepsort_tracker()
    cap, i, out = cv2.VideoCapture(str(video)), 0, []
    while (got := cap.read())[0]:
        if i % EVERY == 0:
            people, confirmed = step_tracker(tracker, got[1], detector(got[1]))
            boxes = {k: v[0] for k, v in people.items() if k in confirmed}
            out += [{"kind": e.kind, "t": round(e.t, 2)} for e in rules.step(i / FPS, got[1], boxes)
                    if e.kind in ("left", "removed")]
        i += 1
    return out, i / FPS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--alerts", type=Path, help="score the alerts saved in this earlier output; nothing is run again")
    ap.add_argument("--clips", default=",".join(CLIPS), help="other clip names, for a dry run on tuning clips")
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: this set has been scored.")
    zones = json.loads((ROOT / "configs/cameras/caviar_inria_tune.json").read_text())[""]["zones"]
    saved = {c["clip"]: (c["alerts"], c["seconds"]) for c in json.loads(a.alerts.read_text())["clips"]} if a.alerts else {}
    rows = []
    for name in a.clips.split(","):
        video = a.videos / f"{name}.mpg"
        truth = leaving(a.videos / video.with_suffix(".truth").read_text().strip())
        found, seconds = saved[name] if saved else alerts(video, zones)
        due = None if truth is None else truth[0] + HOLD_S - 2
        good = [e for e in found if due is not None and e["t"] >= due]
        rows.append({"clip": name, "seconds": seconds, "leaving_object": truth, "alerts": found,
                     "left_caught": None if truth is None else any(e["kind"] == "left" for e in good),
                     "removed_caught": any(e["kind"] == "removed" for e in good) if name == "LeftBag_PickedUp" else None})
    timed = [r for r in rows if r["left_caught"] is not None]
    expected = sum(r["left_caught"] is True for r in rows) + sum(r["removed_caught"] is True for r in rows)
    out = {"data_source": "CAVIAR INRIA bag clips (locked), CC BY-SA", "hold_s": HOLD_S, "clips": rows,
           "left": {"events": len(timed), "caught": sum(r["left_caught"] for r in timed)},
           "removed": {"events": sum(r["removed_caught"] is not None for r in rows),
                       "caught": sum(r["removed_caught"] is True for r in rows)},
           "other_alerts": sum(len(r["alerts"]) for r in timed) - expected,
           "minutes": round(sum(r["seconds"] for r in rows) / 60, 1)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

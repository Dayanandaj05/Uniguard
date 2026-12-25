"""Run the app's detector, tracker and rules on the SIMULATED clips and score them against the exact truth.

    python scripts/synth/logic_test.py --clips cache/mission/blender/logic --out outputs/experiments/.../logic.json

This tests whether the LOGIC does what it says. It says nothing about accuracy on real footage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experts.distress import distress_cues  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402
from src.rules.engine import BehaviourRules  # noqa: E402
from src.rules.zones import inside, validate  # noqa: E402

HOLD_S, LOITER_S, FPS = 15, 10, 8.0
POSTURES = {"crouch": "crouching", "face": "hands covering face"}


def zone_truth(meta: dict) -> list[dict]:
    """Entry and loitering times from the true person boxes (feet = bottom middle)."""
    w, h = meta["size"]
    polygon = meta["zone"]
    events, since = [], None
    for row in meta["frames"]:
        box = row["person"]
        here = bool(box) and inside(((box[0] + box[2]) / 2 / w, box[3] / h), polygon)
        if here and since is None:
            since = row["t"]
            events.append({"kind": "entry", "t": since})
        elif here and since is not None and row["t"] - since >= LOITER_S and not any(e["kind"] == "loitering" for e in events):
            events.append({"kind": "loitering", "t": since + LOITER_S})
        elif not here:
            since = None
    return events


def run_clip(video: Path, meta: dict, detector) -> tuple[list[dict], dict[str, list]]:
    """(rule events, per-track keypoints) from the app's own pipeline."""
    from src.frontend.tracks import deepsort_tracker
    from src.live.tracklog import step_tracker

    w, h = meta["size"]
    rules = validate({"zones": [{"name": "zone", "polygon": meta["zone"], "entry": True, "loiter_s": LOITER_S}],
                      "left_object_s": HOLD_S, "removed_object_s": HOLD_S})
    engine, tracker = BehaviourRules(rules), deepsort_tracker()
    cap, i, events, points = cv2.VideoCapture(str(video)), 0, [], {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        people, confirmed = step_tracker(tracker, frame, detector(frame))
        boxes = {k: v[0] for k, v in people.items() if k in confirmed}
        for k in boxes:
            points.setdefault(k, []).append((i, np.asarray(people[k][1], dtype=float)))
        events += [{"kind": e.kind, "t": e.t} for e in engine.step(i / FPS, frame, boxes)]
        i += 1
    cap.release()
    return events, points


def cues(points: dict, cfg: dict) -> set[str]:
    """Posture cues seen in any 5 s window of any track."""
    found: set[str] = set()
    window = int(5 * FPS)
    for track in points.values():
        series = np.zeros((track[-1][0] + 1, 17, 3))
        for i, k in track:
            series[i] = k
        for start in range(0, max(len(series) - window // 2, 1), window // 2):
            found |= set(distress_cues(series[start:start + window], FPS, cfg, holds={p: 1.0 for p in POSTURES.values()}))
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    from src.frontend.tracks import yolo_pose_detector

    detector = yolo_pose_detector(str(ROOT / "weights/yolov8n-pose.pt"), "mps")
    cfg = load_pose_rules_config()
    totals: dict[str, dict[str, int]] = {}
    rows = []
    for path in sorted(a.clips.glob("*.json")):
        meta = json.loads(path.read_text())
        video = path.with_suffix(".mp4")
        events, points = run_clip(video, meta, detector)
        truth = zone_truth(meta)
        for e in meta["events"]:
            if e["kind"] in ("left", "removed"):  # due once the change has lasted HOLD_S
                truth.append({"kind": e["kind"], "t": e["t"] + HOLD_S})
        for name in ("entry", "loitering", "left", "removed"):
            want = [e["t"] for e in truth if e["kind"] == name]
            got = [e["t"] for e in events if e["kind"] == name]
            hit = sum(any(-4 <= g - w <= 10 for g in got) for w in want)
            row = totals.setdefault(name, {"true": 0, "caught": 0, "extra": 0})
            row["true"] += len(want)
            row["caught"] += hit
            row["extra"] += max(len(got) - hit, 0)
        seen = cues(points, cfg)
        for kind, cue in POSTURES.items():
            row = totals.setdefault(cue, {"true": 0, "caught": 0, "extra": 0})
            if meta["kind"] == kind:
                row["true"] += 1
                row["caught"] += cue in seen
            elif not (kind == "crouch" and meta["kind"] in ("left", "pickup", "removed")):  # those do crouch
                row["extra"] += cue in seen
        rows.append({"clip": path.stem, "truth": truth, "events": events, "cues": sorted(seen)})
        print(path.stem, [(e["kind"], round(e["t"])) for e in events], sorted(seen), flush=True)
    for v in totals.values():
        v["recall"] = v["caught"] / v["true"] if v["true"] else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"data_source": "SIMULATED (Blender, MPFB, CMU mocap): a logic test, not real accuracy",
                                 "clips": len(rows), "results": totals, "per_clip": rows}, indent=1))
    print(json.dumps(totals))


if __name__ == "__main__":
    main()

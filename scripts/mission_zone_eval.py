"""Zone entry and loitering against CAVIAR's per-person annotations.

    python scripts/mission_zone_eval.py track  --videos DIR --cache DIR           # our tracker, once per video
    python scripts/mission_zone_eval.py score  --videos DIR --cache DIR --zones FILE --out FILE [--params JSON]

Truth comes from the dataset's hand-labelled boxes only: a person enters a zone when their annotated feet move into
it, and loiters when they stay. Predictions come from our detector, tracker and rules. An alert matches a true event
of the same zone and kind within TOLERANCE seconds, one to one.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rules.motion import Movers  # noqa: E402
from src.rules.people import PeopleRules  # noqa: E402
from src.rules.zones import CameraRules, inside, validate  # noqa: E402

FPS, EVERY = 25.0, 2  # CAVIAR is 25 fps; every second frame is about what the live tracker keeps up with
TOLERANCE, TRUE_MIN_S, TRUE_GAP_S = 4.0, 0.5, 1.0


def ground_truth(xml: Path) -> dict[str, list[tuple[float, float, float]]]:
    """Person ID to [(seconds, feet x, feet y)] in pixels."""
    out: dict[str, list[tuple[float, float, float]]] = {}
    for frame in ET.parse(xml).getroot().iter("frame"):
        t = int(frame.get("number")) / FPS
        for obj in frame.find("objectlist").findall("object"):
            box = obj.find("box")
            out.setdefault(obj.get("id"), []).append(
                (t, float(box.get("xc")), float(box.get("yc")) + float(box.get("h")) / 2))
    return out


def true_events(people: dict, rules: CameraRules, shape: tuple[int, int]) -> list[dict[str, Any]]:
    h, w = shape
    events = []
    for person, path in people.items():
        for zone in rules.zones:
            if zone.ignore:
                continue
            since = last = None
            entered = loitered = False
            for t, x, y in path:
                if not inside((x / w, min(y / h, 0.999)), zone.polygon):
                    if last is not None and t - last > TRUE_GAP_S:
                        since, entered, loitered = None, False, False
                    continue
                since = t if since is None else since
                last = t
                if zone.entry and not entered and t - since >= TRUE_MIN_S:
                    entered = True
                    events.append({"kind": "entry", "zone": zone.name, "t": since, "person": person})
                if zone.loiter_s is not None and not loitered and t - since >= zone.loiter_s:
                    loitered = True
                    events.append({"kind": "loitering", "zone": zone.name, "t": t, "person": person})
    return events


def track(video: Path, cache: Path, movers: bool = False) -> None:
    from src.frontend.tracks import deepsort_tracker, yolo_pose_detector
    from src.live.tracklog import step_tracker

    detector = yolo_pose_detector(str(ROOT / "weights/yolov8n-pose.pt"), "mps")
    tracker, cap, rows, i, shape = deepsort_tracker(), cv2.VideoCapture(str(video)), [], 0, (288, 384)
    motion = Movers() if movers else None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % EVERY == 0:
            shape = frame.shape[:2]
            people, confirmed = step_tracker(tracker, frame, detector(frame))
            boxes = {k: v[0] for k, v in people.items() if k in confirmed}
            if motion is not None:
                boxes.update(motion.step(i / FPS, frame, boxes.values()))
            rows.append({"t": i / FPS, "people": boxes})
        i += 1
    cap.release()
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"{video.stem}.json").write_text(json.dumps({"shape": shape, "seconds": i / FPS, "frames": rows}))


def predicted(data: dict, rules: CameraRules, params: dict) -> list[dict[str, Any]]:
    engine = PeopleRules(rules, **params)
    out = []
    for row in data["frames"]:
        out += [{"kind": e.kind, "zone": e.zone, "t": e.t, "person": e.person}
                for e in engine.step(row["t"], row["people"], tuple(data["shape"]))]
    return out


def match(truth: list, found: list) -> int:
    """Greedy one-to-one matching, closest in time first. A loiter alert is timed when the limit is reached."""
    pairs = sorted((abs(a["t"] - b["t"]), i, j) for i, a in enumerate(truth) for j, b in enumerate(found)
                   if a["kind"] == b["kind"] and a["zone"] == b["zone"] and abs(a["t"] - b["t"]) <= TOLERANCE)
    used_a, used_b = set(), set()
    for _, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return len(used_a)


def score(videos: Path, cache: Path, zones: Path, params: dict) -> dict[str, Any]:
    """`zones`: {view name: camera rules}; a view's videos are those whose name ends with it ('' = all)."""
    views = {k: validate(v) for k, v in json.loads(zones.read_text()).items()}
    total = {k: {"true": 0, "caught": 0, "alerts": 0} for k in ("entry", "loitering")}
    hours, rows = 0.0, []
    for video in sorted(videos.glob("*.mpg")):
        rules = next((r for k, r in views.items() if video.stem.endswith(k)), None)
        xml = sorted(videos.glob("*.xml"))
        cached = cache / f"{video.stem}.json"
        truth_file = video.with_suffix(".truth")  # "<video>.truth" names the XML that belongs to the video
        if rules is None or not cached.is_file() or not truth_file.is_file() or not xml:
            continue
        data = json.loads(cached.read_text())
        truth = true_events(ground_truth(videos / truth_file.read_text().strip()), rules, tuple(data["shape"]))
        found = predicted(data, rules, params)
        hours += data["seconds"] / 3600
        for kind, t in total.items():
            a = [e for e in truth if e["kind"] == kind]
            b = [e for e in found if e["kind"] == kind]
            t["true"] += len(a)
            t["alerts"] += len(b)
            t["caught"] += match(a, b)
        rows.append({"video": video.stem, "truth": truth, "found": found})
    for t in total.values():
        t["recall"] = t["caught"] / t["true"] if t["true"] else None
        t["false_alarms"] = t["alerts"] - t["caught"]
        t["false_per_hour"] = t["false_alarms"] / hours if hours else None
    return {"data_source": f"CAVIAR (CC BY-SA), {videos.name}", "videos": len(rows), "hours": hours,
            "tolerance_s": TOLERANCE, "params": params, "results": total, "per_video": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["track", "score"])
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--zones", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--movers", action="store_true", help="add motion regions to the detected people")
    ap.add_argument("--skip", default="", help="comma-separated name parts of videos to leave out")
    a = ap.parse_args()
    skip = [s for s in a.skip.split(",") if s]
    if a.step == "track":
        for video in sorted(a.videos.glob("*.mpg")):
            if not any(s in video.stem for s in skip) and not (a.cache / f"{video.stem}.json").is_file():
                track(video, a.cache, a.movers)
                print(video.stem, flush=True)
        return
    result = score(a.videos, a.cache, a.zones, json.loads(a.params))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("videos", "hours", "results")}, indent=1))


if __name__ == "__main__":
    main()

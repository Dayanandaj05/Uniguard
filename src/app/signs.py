"""The live app's distress signs (src/person/signs.py) on a recording that has already been tracked."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from src.actions.alert_record import build_alert_record
from src.experts.distress import HOLD_SECONDS
from src.person.signs import for_camera
from src.rules.zones import CameraRules

# raised hands and covered faces are followed over time as signs; lying down stays part of the fall module
LIVE_HOLDS = {"lying down": HOLD_SECONDS["lying down"]}
CLOSE_AFTER_S = 30.0  # as configs/live.yaml: a sign seen again within this time is the same incident
ORDER = ("Watch", "Potential", "Critical")


def sign_incidents(video: Path, tracked: Mapping[str, Any], rules: CameraRules | None = None) -> list[dict[str, Any]]:
    """One entry per person and incident: strongest report, when it began and when it was strongest."""
    monitor, fps = for_camera(rules or CameraRules()), float(tracked["fps"])
    found: list[dict[str, Any]] = []
    open_: dict[int, dict[str, Any]] = {}
    cap = cv2.VideoCapture(str(video))
    shape = (int(tracked["height"]), int(tracked["width"]))
    for i in range(int(tracked["num_frames"])):
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        people = {str(tid): (np.asarray(b[i], float), np.asarray(k[i])) for tid, b, k in
                  zip(tracked["track_ids"], tracked["boxes"], tracked["tracks"]) if b[i] is not None}
        monitor.step(t, people, shape, frame)
        for r in monitor.take():
            old = open_.get(r["number"])
            if old is None or t - old["last"] >= CLOSE_AFTER_S:
                old = open_[r["number"]] = dict(r, start=max(0.0, t - r["seconds"]), last=t)
                found.append(old)
            elif (ORDER.index(r["level"]), r["seconds"]) >= (ORDER.index(old["level"]), old["seconds"]):
                old.update(r)
            old["last"] = t
    cap.release()
    return found


def add_signs(alerts: list[dict[str, Any]], video: Path, tracked: Mapping[str, Any],
              rules: CameraRules | None = None) -> list[dict[str, Any]]:
    """`alerts` with the signs added. Somebody lying still after a fall is added to the alert of that fall."""
    out = list(alerts)
    for r in sign_incidents(video, tracked, rules):
        falls = [a for a in alerts if a["module"] == "Distress" and a.get("cue") in ("fall", "lying down")
                 and 0 <= r["at"] - float(str(a["timestamp"]).split("+")[1].rstrip("s")) + 5.0 <= 60.0]
        if "down" in r["signs"] and falls:
            falls[-1]["rule_fired"] += f"; then {r['reason'][0].lower()}{r['reason'][1:]}"
            falls[-1]["level"] = "Critical"
            continue
        ids = r["ids"]
        record = build_alert_record(category=r["category"], level=r["level"], track_id=",".join(ids), expert_scores={},
                                    rule_fired=r["reason"], timestamp=f"video+{r['at']:.2f}s",
                                    attribution={"attribution_label": "scored individually", "track_ids": ids})
        out.append(record | {"module": "Distress", "cue": r["category"], "event_s": round(r["start"], 2),
                             "event_frame": int(r["start"] * float(tracked["fps"]))})
    return sorted(out, key=lambda a: float(str(a["timestamp"]).split("+")[1].rstrip("s")))

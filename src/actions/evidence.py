"""Evidence for each alert: the annotated window as a short clip and a crop of the attributed person."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2


def alert_window(alert: Mapping[str, Any], result: Mapping[str, Any]) -> Mapping[str, Any]:
    """The window that raised the alert (its end time is the alert timestamp)."""
    t = float(str(alert["timestamp"]).split("+")[1].rstrip("s"))
    return min(result["windows"], key=lambda w: abs(w["end_frame"] / result["fps"] - t))


def save_evidence(video: Path, annotated: Path, tracked: Mapping[str, Any], result: Mapping[str, Any],
                  out: Path) -> None:
    """Write clips and crops under `out` and record their paths on the alerts (in place).

    The crop comes from the original video; the attribution behind it is heuristic.
    """
    for k, alert in enumerate(result["alerts"]):
        w = alert_window(alert, result)
        out.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(annotated))
        cap.set(cv2.CAP_PROP_POS_FRAMES, w["start_frame"])
        writer, clip = None, out / f"alert_{k}.mp4"
        for _ in range(w["start_frame"], w["end_frame"]):
            ok, frame = cap.read()
            if not ok:
                break
            if writer is None:
                size = (frame.shape[1], frame.shape[0])
                writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"avc1"), result["fps"], size)
                if not writer.isOpened():
                    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), result["fps"], size)
            writer.write(frame)
        cap.release()
        if writer is not None:
            writer.release()
            alert["clip_path"] = str(clip)
        tid = str(w["track_id"])
        if tid not in tracked["track_ids"]:
            continue
        boxes = tracked["boxes"][tracked["track_ids"].index(tid)]
        seen = [i for i in range(w["start_frame"], w["end_frame"]) if boxes[i] is not None]
        if not seen:
            continue
        i = seen[len(seen) // 2]
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        cap.release()
        x1, y1, x2, y2 = (max(0, int(v)) for v in boxes[i])
        if ok and x2 > x1 and y2 > y1:
            crop = out / f"alert_{k}_person.jpg"
            cv2.imwrite(str(crop), frame[y1:y2, x1:x2])
            alert["crop_path"] = str(crop)

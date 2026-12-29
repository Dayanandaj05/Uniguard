"""Evidence of one live alert: a tagged clip around it, the person, a key frame and a heatmap.

Drawing is the file pipeline's (`src/actions/evidence._tag`), fed from the rolling buffer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from src.actions.evidence import _in_frame, _tag, _write
from src.live.tracklog import Tracked
from src.xai.gradcam import overlay
from src.xai.render import COLOURS


@dataclass
class Heat:
    """Heatmaps and the stream time of the frame each one belongs to."""

    times: np.ndarray
    cams: np.ndarray


def person_heat(person: Mapping[str, Any], times: Sequence[float], shape: tuple[int, int]) -> Heat:
    """The suspicious-activity module's per-person maps, placed back into the frame."""
    picks, cams = _in_frame(person, shape)
    return Heat(np.asarray([times[p] for p in picks]), cams)


def _mark(frame: np.ndarray, at: float, alert: Mapping[str, Any], scale: float) -> np.ndarray:
    """What a behaviour rule reacted to: the object, or the zone and (at that moment) whoever was in it."""
    mark = alert.get("mark")
    if mark is None:
        return frame
    out, (h, w) = frame.copy(), frame.shape[:2]
    if mark["zone"]:
        points = np.array([[x * w, y * h] for x, y in mark["zone"]], np.int32)
        cv2.polylines(out, [points], True, (255, 180, 125), 2, cv2.LINE_AA)
    if not mark["zone"] or abs(at - mark["t"]) <= 0.5:  # an object stays; a person moves on
        x1, y1, x2, y2 = (int(round(v * scale)) for v in mark["box"])
        cv2.rectangle(out, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), COLOURS[alert["level"]], 2, cv2.LINE_AA)
    return out


def write_evidence(folder: Path, alert: dict[str, Any], clip: Sequence[tuple[float, np.ndarray]],
                   records: Sequence[Tracked], scale: float, fps: float, heat: Heat | None) -> dict[str, str]:
    """Write clip.mp4, key.jpg, person.jpg and heatmap.jpg as far as possible; returns their file names.

    `clip` is (time, JPEG bytes) from the buffer; `records` the tracker output of the same span; `scale`
    converts its boxes to the size of the buffered frames.
    """
    if not clip:
        return {}
    folder.mkdir(parents=True, exist_ok=True)
    times = np.asarray([t for t, _ in clip])
    frames = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for _, j in clip]
    ids = [t for t in str(alert.get("track_id") or "").split(",") if t and t != "None"]
    frames = [_mark(f, float(t), alert, scale) for f, t in zip(frames, times)]
    # for each clip frame, the tracker output closest in time (if it is close enough to be the same moment)
    stamps = np.asarray([r.ts for r in records])
    everyone = list(dict.fromkeys(t for r in records for t in r.people))
    boxes: dict[str, list] = {t: [None] * len(clip) for t in everyone}
    points: dict[str, np.ndarray] = {t: np.zeros((len(clip), 17, 3), np.float32) for t in everyone}
    for i, at in enumerate(times):
        if not len(stamps):
            break
        r = records[int(np.argmin(np.abs(stamps - at)))]
        if abs(r.ts - at) > 0.25:
            continue
        for tid, (box, kpts) in r.people.items():
            boxes[tid][i] = [v * scale for v in box]
            points[tid][i] = kpts * np.array([scale, scale, 1.0], np.float32)
    tracked = {"track_ids": everyone, "boxes": [boxes[t] for t in everyone], "tracks": [points[t] for t in everyone]}
    event = alert.get("event_s")
    drawn = dict(alert, event_frame=None if event is None else int(np.searchsorted(times, event - 1e-6)))

    def cam(at: float) -> np.ndarray | None:
        if heat is None or not heat.times[0] - 0.2 <= at <= heat.times[-1] + 0.2:
            return None  # the heatmap only describes the scored window
        return heat.cams[int(np.argmin(np.abs(heat.times - at)))]

    out = {"clip": "clip.mp4"}
    _write(folder / "clip.mp4", [_tag(f, i, tracked, drawn, ids, cam(times[i])) for i, f in enumerate(frames)], fps)

    inside = [i for i in range(len(clip)) if times[i] <= float(alert["stream_s"])] or list(range(len(clip)))
    seen = [i for i in inside if any(t in boxes and boxes[t][i] is not None for t in ids)]
    main = next((t for t in ids if t in boxes and any(boxes[t][i] is not None for i in seen)), None)
    if main is None:
        key = inside[int(len(inside) * 0.75)] if alert.get("mark") is None else \
            int(np.argmin(np.abs(times - alert["mark"]["t"])))
    else:
        visible = [i for i in seen if boxes[main][i] is not None]
        area = lambda i: (boxes[main][i][2] - boxes[main][i][0]) * (boxes[main][i][3] - boxes[main][i][1])
        key = visible[-1] if alert.get("module") == "Distress" else max(visible, key=area)
    cv2.imwrite(str(folder / "key.jpg"), _tag(frames[key], key, tracked, drawn, ids, None))
    out["key_frame"] = "key.jpg"
    if main is not None:
        x1, y1, x2, y2 = (max(0, int(v)) for v in boxes[main][key])
        crop = frames[key][y1:y2, x1:x2]
        if crop.size:
            cv2.imwrite(str(folder / "person.jpg"), crop)
            out["person"] = "person.jpg"
    second = ids[1] if len(ids) == 2 and alert.get("module") == "Violence" else None
    if second in boxes and boxes[second][key] is not None:
        x1, y1, x2, y2 = (max(0, int(v)) for v in boxes[second][key])
        crop = frames[key][y1:y2, x1:x2]
        if crop.size:
            cv2.imwrite(str(folder / "person2.jpg"), crop)
            out["person2"] = "person2.jpg"
    here = cam(times[key])
    if here is not None:
        full = overlay(cv2.cvtColor(frames[key], cv2.COLOR_BGR2RGB), here)
        if main is not None:
            x1, y1, x2, y2 = (max(0, int(v)) for v in boxes[main][key])
            cv2.rectangle(full, (x1, y1), (x2, y2), COLOURS[alert["level"]], 2)
        cv2.imwrite(str(folder / "heatmap.jpg"), full)
        out["heatmap"] = "heatmap.jpg"
    return out

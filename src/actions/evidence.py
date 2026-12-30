"""Evidence for each alert: a clip that tags the person and says why, their image, and a heatmap.

The tagged person is a heuristic choice unless a module scored people individually, and every frame
says so. The heatmap shows where the violence CNN-LSTM looked; posture alerts highlight the joints
that triggered them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import cv2
import numpy as np

from src.common.video import seek
from src.experts.distress import JOINTS
from src.fusion.suspect import rank_suspects
from src.xai.gradcam import overlay
from src.xai.render import COLOURS, EDGES, MIN_WIDTH

# (start_frame, end_frame) -> (frame numbers, heatmaps), for violence alerts
HeatFn = Callable[[int, int], "tuple[np.ndarray, np.ndarray]"]


def alert_window(alert: Mapping[str, Any], result: Mapping[str, Any]) -> Mapping[str, Any]:
    """The window that raised the alert (its end time is the alert timestamp)."""
    t = float(str(alert["timestamp"]).split("+")[1].rstrip("s"))
    return min(result["windows"], key=lambda w: abs(w["end_frame"] / result["fps"] - t))


def _write(path: Path, frames: list[np.ndarray], fps: float) -> None:
    size = (frames[0].shape[1], frames[0].shape[0])
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            break
    else:
        raise RuntimeError("this OpenCV build cannot write MP4 video (no avc1 or mp4v codec)")
    for f in frames:
        writer.write(f)
    writer.release()


def banner_lines(alert: Mapping[str, Any], ids: list[str], note: str, early: bool) -> list[str]:
    """The two lines burned into evidence, in the operator's words. Model names and scores stay in the record."""
    what = str(alert.get("cue") or alert.get("module") or "Alert")
    head = "Before the event" if early else f"{what[:1].upper()}{what[1:]}: {str(alert['level']).lower()} alert"
    found = alert.get("attribution", {}).get("attribution_label", "")
    if found == "could not tell who":
        who = "Could not tell who"
    elif not ids:
        who = "No person identified"
    else:
        who = f"Person {' and '.join(ids)}" + (f" ({'best guess' if found == 'heuristic attribution' else found})" if found else "")
    return [head, who + (f". {note[:1].upper()}{note[1:]}" if note else "")]


def _tag(frame: np.ndarray, i: int, tracked: Mapping[str, Any], alert: Mapping[str, Any], ids: list[str],
         heat: np.ndarray | None) -> np.ndarray:
    img = frame.copy()
    if heat is not None:
        img = overlay(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), heat, strength=0.45)
    scale = max(1.0, MIN_WIDTH / img.shape[1])
    if scale > 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    early = alert.get("event_frame") is not None and i < alert["event_frame"]
    colour = (110, 110, 110) if early else COLOURS[alert["level"]]  # no alarm colour before the event
    # violence names people only by a heuristic (no ground truth yet), so the tag says where they are, not what they did
    role = {"Distress": "PERSON", "Violence": "NEAR THE ACTION"}.get(alert.get("module"), "FLAGGED PERSON")
    for other, boxes in zip(tracked["track_ids"], tracked["boxes"]):
        if boxes[i] is None:
            continue
        x1, y1, x2, y2 = (int(v * scale) for v in boxes[i])
        main = other in ids
        cv2.rectangle(img, (x1, y1), (x2, y2), colour if main else (170, 170, 170), 3 if main else 1)
        if main:
            label = f"{role} ID {other}"
            y = max(18, y1 - 6)
            lx = max(0, min(x1, img.shape[1] - (9 * len(label) + 8)))  # keep the label inside the frame
            cv2.rectangle(img, (lx, y - 16), (lx + 9 * len(label) + 8, y + 4), colour, -1)
            cv2.putText(img, label, (lx + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for tid in ids:
        if "tracks" not in tracked or tid not in tracked["track_ids"]:
            continue
        idx = tracked["track_ids"].index(tid)
        if tracked["boxes"][idx][i] is None:
            continue
        k = np.asarray(tracked["tracks"][idx][i]).astype(float).copy()
        k[:, :2] *= scale
        hot = set(JOINTS.get(alert.get("cue", ""), ()))
        for a, b in EDGES:
            if k[a, 2] >= 0.3 and k[b, 2] >= 0.3:
                cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), (255, 255, 255), 1,
                         cv2.LINE_AA)
        for j in hot:
            if k[j, 2] >= 0.3:
                cv2.circle(img, (int(k[j, 0]), int(k[j, 1])), 5, (0, 255, 255), -1, cv2.LINE_AA)
    note = "colours show where the model looked" if heat is not None else \
        "yellow dots are the body points used" if JOINTS.get(alert.get("cue", "")) else ""
    if not any(t in tracked["track_ids"] and tracked["boxes"][tracked["track_ids"].index(t)][i] is not None
               for t in ids) and ids:
        note = f"ID {', '.join(ids) or '-'} not tracked in this frame"
    lines = banner_lines(alert, ids, note, early)
    banner = np.full((44, img.shape[1], 3), 25, np.uint8)
    for n, text in enumerate(lines):
        fit = (img.shape[1] - 12) / (len(text) * 20.0)  # Hershey simplex is about 20 px a character at scale 1
        if fit < 0.32:  # still too long at the smallest legible size: cut with an ellipsis
            text = text[:int((img.shape[1] - 12) / (0.32 * 20)) - 1] + "~"
        cv2.putText(banner, text, (6, 17 + 19 * n), cv2.FONT_HERSHEY_SIMPLEX, max(0.32, min(0.55, fit)),
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([banner, img])


def _in_frame(person: Mapping[str, Any], shape: tuple[int, int]) -> "tuple[np.ndarray, np.ndarray]":
    """Place one person's crop heatmaps back at their boxes, as (frame numbers, full-frame heatmaps)."""
    cams = np.zeros((len(person["picks"]), *shape), np.float32)
    for k, (box, cam) in enumerate(zip(person["boxes"], person["cams"])):
        if box is None:
            continue
        x1, y1, x2, y2 = (max(0, int(v)) for v in box)
        area = cams[k, y1:y2, x1:x2]
        if area.size:
            area[:] = cv2.resize(cam.astype(np.float32), (area.shape[1], area.shape[0]))
    return np.asarray(person["picks"]), cams


def save_evidence(video: Path, tracked: Mapping[str, Any], result: Mapping[str, Any], out: Path,
                  heat_fn: HeatFn | None = None) -> None:
    """Write clip, person image and heatmap under `out` and record their paths on the alerts."""
    for n, alert in enumerate(result["alerts"]):
        person = alert.pop("heat", None)  # per-person heatmaps from the suspicious-activity module
        w = alert_window(alert, result)
        out.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        seek(cap, video, w["start_frame"])
        frames = []
        for _ in range(w["start_frame"], w["end_frame"]):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            continue
        ids = [t for t in str(alert.get("track_id") or "").split(",") if t in tracked["track_ids"]]
        # the tagged person seen longest in this window goes first
        ids.sort(key=lambda t: -sum(b is not None for b in
                                    tracked["boxes"][tracked["track_ids"].index(t)][w["start_frame"]:w["end_frame"]]))
        heat = None
        if heat_fn is not None and alert.get("module") == "Violence":
            heat = heat_fn(w["start_frame"], w["end_frame"])
        if heat is not None:
            ranked = rank_suspects(tracked, w["start_frame"], w["start_frame"] + len(frames), heat[0], heat[1],
                                   (frames[0].shape[1], frames[0].shape[0]), min_frames=len(frames) // 3)
            ids = [t for t, _ in ranked[:2]]  # empty: better to name nobody than a bystander
            alert["track_id"] = ",".join(ids) or None
            label = "near the action (heuristic, not verified)" if ids else "no one tracked long enough to single out"
            alert["attribution"] = {"attribution_label": label, "track_ids": ids, "scores": dict(ranked[:5])}
        if person is not None:
            heat = _in_frame(person, frames[0].shape[:2])
        clip = []
        for k, f in enumerate(frames):
            i = w["start_frame"] + k
            cam = None if heat is None else heat[1][int(np.argmin(np.abs(heat[0] - i)))]
            clip.append(_tag(f, i, tracked, alert, ids, cam))
        _write(out / f"alert_{n}.mp4", clip, result["fps"])
        alert["clip_path"] = str(out / f"alert_{n}.mp4")
        if not ids:
            continue
        boxes = tracked["boxes"][tracked["track_ids"].index(ids[0])]
        seen = [i for i in range(w["start_frame"], w["start_frame"] + len(frames)) if boxes[i] is not None]
        if not seen:
            continue
        if alert.get("module") == "Distress":
            i = seen[-1]  # the posture they ended up in
        else:  # the clearest view: the largest box
            i = max(seen, key=lambda j: (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1]))
        x1, y1, x2, y2 = (max(0, int(v)) for v in boxes[i])
        crop = frames[i - w["start_frame"]][y1:y2, x1:x2]
        if crop.size == 0:
            continue
        cv2.imwrite(str(out / f"alert_{n}_person.jpg"), crop)
        alert["crop_path"] = str(out / f"alert_{n}_person.jpg")
        if heat is not None:
            cam = heat[1][int(np.argmin(np.abs(heat[0] - i)))]
            full = overlay(cv2.cvtColor(frames[i - w["start_frame"]], cv2.COLOR_BGR2RGB), cam)
            cv2.rectangle(full, (x1, y1), (x2, y2), COLOURS[alert["level"]], 2)
            cv2.imwrite(str(out / f"alert_{n}_heatmap.jpg"), full)
            alert["heatmap_path"] = str(out / f"alert_{n}_heatmap.jpg")

"""Tune the object rules on real MEVA footage: false alarms as it is, detections with objects composited into it.

    python scripts/mission_object_tune.py --out outputs/experiments/2026-12-25_object_rules/tune.json

The composited objects are drawn shapes pasted where people actually walked. They are SEMI-SYNTHETIC: good for
choosing settings, never a measure of real accuracy (the locked real clips do that, once).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rules.objects import WIDTH, StaticObjects  # noqa: E402
from src.rules.verify import PersonCheck  # noqa: E402

FPS, HOLD_S, APPEAR_S, CLIP_S, PER_VIDEO, SEED = 5.0, 15.0, 25.0, 75.0, 6, 42


def frames_and_people(video: Path, cache: Path) -> tuple[np.ndarray, list]:
    """The video at FPS, at the rule's work width, with person boxes (cached)."""
    from ultralytics import YOLO

    saved = cache / f"{video.stem}.npz"
    if saved.is_file():
        z = np.load(saved)
        return z["frames"], json.loads(str(z["boxes"]))
    detector = YOLO(str(ROOT / "weights/yolov8n.pt"))
    cap = cv2.VideoCapture(str(video))
    every, frames, boxes, i = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / FPS)), [], [], 0
    while cap.grab():
        if i % every == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            found = detector.predict(f, classes=[0], conf=0.25, device="mps", verbose=False)[0].boxes.xyxy.cpu().numpy()
            scale = WIDTH / f.shape[1]
            frames.append(cv2.resize(f, (WIDTH, round(f.shape[0] * scale)), interpolation=cv2.INTER_AREA))
            boxes.append((found * scale).tolist())
        i += 1
    cache.mkdir(parents=True, exist_ok=True)
    out = np.stack(frames)
    np.savez_compressed(saved, frames=out, boxes=json.dumps(boxes))
    return out, boxes


def thing(rng: np.random.Generator, size: int) -> tuple[np.ndarray, np.ndarray]:
    """A bag-like or box-like patch with texture, and its mask."""
    w, h = size, int(size * rng.uniform(0.6, 1.3))
    base = rng.integers(15, 200, 3)
    patch = np.clip(base + rng.normal(0, 14, (h, w, 3)), 0, 255).astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    if rng.random() < 0.5:
        cv2.ellipse(mask, (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, 255, -1)
    else:
        mask[1:-1, 1:-1] = 255
    cv2.line(patch, (0, h // 3), (w, h // 3), tuple(int(v) for v in base * 0.5), max(1, size // 10))
    return patch, mask


def paste(frame: np.ndarray, patch: np.ndarray, mask: np.ndarray, at: tuple[int, int]) -> np.ndarray:
    x, y = at
    h, w = mask.shape
    out = frame.copy()
    region = out[y:y + h, x:x + w]
    alpha = cv2.GaussianBlur(mask, (3, 3), 0)[..., None] / 255.0
    out[y:y + h, x:x + w] = (patch * alpha + region * (1 - alpha)).astype(np.uint8)
    return out


def injections(videos: list) -> list[dict]:
    """Where and what to add: at a spot somebody's feet have been, so it sits on a floor."""
    rng, out = np.random.default_rng(SEED), []
    for name, frames, boxes in videos:
        feet = [((b[0] + b[2]) / 2, b[3]) for frame in boxes for b in frame]
        n = int(CLIP_S * FPS)
        if not feet or len(frames) < n:
            continue
        for k in range(PER_VIDEO):
            fx, fy = feet[rng.integers(len(feet))]
            patch, mask = thing(rng, int(rng.integers(8, 22)))
            h, w = mask.shape
            x = int(np.clip(fx - w / 2, 0, frames.shape[2] - w))
            y = int(np.clip(fy - h, 0, frames.shape[1] - h))
            out.append({"video": name, "start": int(rng.integers(0, len(frames) - n + 1)), "patch": patch,
                        "mask": mask, "at": (x, y), "kind": "left" if k % 2 == 0 else "removed"})
    return out


CHECK = PersonCheck()


def full_size_check(video: Path, offset: int):
    """A person check on the original video: frame `i` at FPS is native frame `(offset + i) * every`."""
    cap = cv2.VideoCapture(str(video))
    every = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / FPS))
    now = {"i": 0}

    def check(small: np.ndarray, box: tuple) -> bool:
        cap.set(cv2.CAP_PROP_POS_FRAMES, (offset + now["i"]) * every)
        ok, frame = cap.read()
        scale = frame.shape[1] / small.shape[1]
        return ok and CHECK(frame, tuple(v * scale for v in box))

    return check, now


def run(rules: StaticObjects, frames, boxes, now: dict | None = None) -> list:
    events = []
    for i, (f, b) in enumerate(zip(frames, boxes)):
        if now is not None:
            now["i"] = i
        events += rules.step(i / FPS, f, b)
    return events


def evaluate(videos: list, added: list[dict], folder: Path, look: bool, **params) -> dict:
    def watch(name: str, offset: int, frames, boxes) -> list:
        check, now = full_size_check(folder / f"{name}.avi", offset) if look else (None, None)
        return run(StaticObjects(HOLD_S, HOLD_S, is_person=check, **params), frames, boxes, now)
    hours, alerts = 0.0, {"left": 0, "removed": 0}
    for name, frames, boxes in videos:
        for e in watch(name, 0, frames, boxes):
            alerts[e.kind] += 1
        hours += len(frames) / FPS / 3600
    by_name = {n: (f, b) for n, f, b in videos}
    caught, total = {"left": 0, "removed": 0}, {"left": 0, "removed": 0}
    for a in added:
        frames, boxes = by_name[a["video"]]
        n, change = int(CLIP_S * FPS), int(APPEAR_S * FPS)
        clip = frames[a["start"]:a["start"] + n]
        shown = range(change, n) if a["kind"] == "left" else range(0, change)
        with_it = list(clip)
        for i in shown:
            x, y = a["at"]
            h, w = a["mask"].shape
            hidden = any(b[0] < x + w and b[2] > x and b[1] < y + h and b[3] > y + h for b in boxes[a["start"] + i])
            if not hidden:  # somebody nearer the camera stands in front of it
                with_it[i] = paste(clip[i], a["patch"], a["mask"], a["at"])
        x, y = a["at"]
        h, w = a["mask"].shape
        total[a["kind"]] += 1
        caught[a["kind"]] += any(
            e.kind == a["kind"] and APPEAR_S + HOLD_S - 3 <= e.t <= APPEAR_S + HOLD_S + 20
            and e.box[0] < x + w and e.box[2] > x and e.box[1] < y + h and e.box[3] > y
            for e in watch(a["video"], a["start"], with_it, boxes[a["start"]:a["start"] + n]))
    every = sum(alerts.values())
    return {"params": params, "closer_look": look, "normal_hours": hours, "normal_alerts": alerts, "alerts_per_hour": every / hours,
            "caught": caught, "injected": total, "recall": sum(caught.values()) / max(sum(total.values()), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--videos", default="cache/normal/meva", type=Path)
    a = ap.parse_args()
    videos = [(v.stem, *frames_and_people(v, ROOT / "cache/mission/object_frames")) for v in sorted(a.videos.glob("*.avi"))]
    added = injections(videos)
    rows = []
    for diff, area, clear, look in itertools.product((24, 32), (0.0004, 0.0008), (0.0, 2.5), (True,)):
        rows.append(evaluate(videos, added, a.videos, look, diff=diff, min_area=area, clear=clear))
        r = rows[-1]
        print(r["params"], f"recall {r['recall']:.3f} alerts/hour {r['alerts_per_hour']:.1f}", r["caught"], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"data_source": "MEVA normal footage (CC BY 4.0) with SEMI-SYNTHETIC composited "
                                 "objects; used to choose settings only", "videos": len(videos),
                                 "hold_s": HOLD_S, "results": rows}, indent=1))


if __name__ == "__main__":
    main()

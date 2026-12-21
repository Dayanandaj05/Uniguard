"""Prepare clips for labelling who takes part in each fight (ground truth for violence-person attribution).

    python scripts/attribution_labels.py prepare [--n 40] [--seed 42]
    streamlit run src/app/label_attribution.py          # then label in the browser

Picks fight clips from OUR validation split (never the RWF test set) in which the tracker held at least two people, and
renders each one enlarged with every track ID boxed in its own colour, plus a contact sheet. Tracks come from the cached
replay signals (cache/alarms/rwfval, the same tracker output the live pipeline uses), so IDs match what the system sees.
Labels are saved by the labelling page to labels/attribution_rwfval.csv (kept in git: they are hand-made data).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ROOT / "cache" / "alarms" / "rwfval"
CLIPS = ROOT / "cache" / "pack_val" / "rwf_val_clips"
OUT = ROOT / "cache" / "attribution"
SCALE = 2
MIN_FRAMES = 8


def colour(tid: str) -> tuple[int, int, int]:
    """A stable, bright BGR colour per track ID."""
    rng = np.random.default_rng(zlib.crc32(tid.encode()))  # deterministic across runs (str hash is salted)
    hue = int(rng.integers(0, 180))
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def find_video(stem: str) -> Path | None:
    """The validation clip whose file name matches a signals file (signals are named <Label>_<clip stem>.json)."""
    label, _, name = stem.partition("_")
    return next((p for p in CLIPS.glob(f"*/{label}/*") if p.stem == name), None)  # no glob on the name: it may hold [ ]


def draw(frame: np.ndarray, boxes: dict[str, list | None], t: int) -> np.ndarray:
    """Enlarge a frame and draw every tracked person present at frame t with a big ID label."""
    img = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    for tid, b in boxes.items():
        box = b[t] if t < len(b) else None
        if box is None:
            continue
        x1, y1, x2, y2 = (int(v * SCALE) for v in box)
        c = colour(tid)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        label = f"ID {tid}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (x1, max(0, y1 - h - 8)), (x1 + w + 6, max(h + 8, y1)), c, -1)
        cv2.putText(img, label, (x1 + 3, max(h + 3, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, f"frame {t}", (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def render(video: Path, sig: dict, out_mp4: Path, out_sheet: Path) -> None:
    """Write the ID-annotated clip (H.264 via ffmpeg-compatible mp4v fallback) and an 8-frame contact sheet."""
    boxes = dict(zip(sig["track_ids"], sig["boxes"]))
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    drawn = [draw(f, boxes, t) for t, f in enumerate(frames)]
    h, w = drawn[0].shape[:2]
    tmp = out_mp4.with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), sig["fps"] / 2, (w, h))  # half speed, easier to follow
    for d in drawn:
        vw.write(d)
    vw.release()
    import subprocess
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4)],
                   check=True)
    tmp.unlink()
    picks = np.linspace(0, len(drawn) - 1, 8).round().astype(int)
    tiles = [drawn[i] for i in picks]
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    cv2.imwrite(str(out_sheet), sheet)


def prepare(n: int, seed: int) -> None:
    """Choose the clips and render them; writes cache/attribution/manifest.csv."""
    candidates = []
    for f in sorted(SIGNALS.glob("Fight_*.json")):
        sig = json.loads(f.read_text())
        if sig["label"] != 1:
            continue
        held = {tid: sum(b is not None for b in bx) for tid, bx in zip(sig["track_ids"], sig["boxes"])}
        if sum(v >= MIN_FRAMES for v in held.values()) >= 2:
            candidates.append((f, sig, held))
    random.Random(seed).shuffle(candidates)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f, sig, held in candidates[:n]:
        video = find_video(f.stem)
        if video is None:
            print("no video for", f.stem)
            continue
        key = f"clip{len(rows):02d}"
        render(video, sig, OUT / f"{key}.mp4", OUT / f"{key}.jpg")
        rows.append({"key": key, "clip": f.stem, "video": str(video.relative_to(ROOT)),
                     "ids": " ".join(f"{t}:{c}" for t, c in sorted(held.items(), key=lambda x: -x[1]))})
        print(key, f.stem[:50], len(held), "tracks")
    with open(OUT / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips ready (from {len(candidates)} fight clips with 2+ tracked people) -> {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    prepare(a.n, a.seed)


if __name__ == "__main__":
    main()

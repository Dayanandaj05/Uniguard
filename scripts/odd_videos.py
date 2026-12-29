"""Upload awkward videos to a running demo: each must end in an answer or a plain refusal, and the app must stay up.

The videos are made here (synthetic pictures: a robustness check, not an accuracy measurement).

    python scripts/live.py --source demo:demo/demo_day.json --loop --port 8701 --out outputs/cycles/dev_run &
    python scripts/odd_videos.py --url http://127.0.0.1:8701
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cycles/odd_videos.json"
ANSWERS = ("LIVE", "BLACK", "FROZEN")  # a decision, or a plain statement of what is wrong with the picture


def video(path: Path, size: tuple[int, int], seconds: float, fps: float = 25.0, kind: str = "moving") -> Path:
    rng = np.random.default_rng(42)
    w, h = size
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    base = rng.integers(60, 180, (h, w, 3), np.uint8)
    for n in range(max(1, round(seconds * fps))):
        if kind == "black":
            frame = np.zeros((h, w, 3), np.uint8)
        elif kind == "noise":
            frame = rng.integers(0, 255, (h, w, 3), np.uint8)
        elif kind == "still":
            frame = base
        else:
            frame = np.roll(base, n * max(1, w // 100), axis=1)
        out.write(frame)
    out.release()
    return path


def make(folder: Path) -> list[tuple[str, Path]]:
    cases = [("portrait", video(folder / "portrait.mp4", (360, 640), 8)),
             ("tiny", video(folder / "tiny.mp4", (64, 48), 8)),
             ("4k", video(folder / "4k.mp4", (3840, 2160), 6)),
             ("one second", video(folder / "short.mp4", (640, 360), 1)),
             ("2 frames a second", video(folder / "slow.mp4", (640, 360), 12, fps=2)),
             ("60 frames a second", video(folder / "fast.mp4", (640, 360), 6, fps=60)),
             ("odd size", video(folder / "odd.mp4", (642, 362), 8)),
             ("black", video(folder / "black.mp4", (640, 360), 10, kind="black")),
             ("noise", video(folder / "noise.mp4", (640, 360), 8, kind="noise")),
             ("one still picture", video(folder / "still.mp4", (640, 360), 12, kind="still"))]
    whole = video(folder / "whole.mp4", (640, 360), 10).read_bytes()
    for name, data in (("cut off half way", whole[: len(whole) // 2]), ("empty file", b""), ("text renamed", b"hello\n" * 100)):
        path = folder / f"{name.replace(' ', '_')}.mp4"
        path.write_bytes(data)
        cases.append((name, path))
    return cases


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--url", default="http://127.0.0.1:8701")
    url = args.parse_args().url
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, path in make(Path(tmp)):
            sent = time.monotonic()
            with path.open("rb") as handle:
                reply = requests.post(f"{url}/api/demo/videos", files={"file": (path.name, handle)}, timeout=60)
            row = {"case": name, "status": reply.status_code}
            if reply.status_code == 422:
                row.update(outcome="refused", message=reply.json().get("detail"))
            elif reply.ok:
                scene, state, seen = reply.json()["scene"], None, []
                while time.monotonic() - sent < 30:
                    time.sleep(0.25)
                    now = requests.get(f"{url}/api/demo/state", timeout=10).json()
                    state = now["state"]
                    if state not in seen:
                        seen.append(state)
                    if now.get("scene_index") == scene and state in ANSWERS and time.monotonic() - sent > 4:
                        break
                row.update(outcome="answered" if state in ANSWERS else "NO ANSWER", state=state, level=now.get("level"),
                           seconds=round(time.monotonic() - sent, 1), states=seen)
            else:
                row.update(outcome="ERROR", message=reply.text[:200])
            results.append(row)
            print(json.dumps(row), flush=True)
    bad = [r["case"] for r in results if r["outcome"] in ("NO ANSWER", "ERROR")]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"data_source": "synthetic videos made by scripts/odd_videos.py (robustness only)",
                               "cases": results, "failed": bad}, indent=1))
    print("failed:", bad)


if __name__ == "__main__":
    main()

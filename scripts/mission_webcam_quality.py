"""The live app on a webcam-like copy of videos it has already played (Sprint 8, step 3).

    python scripts/mission_webcam_quality.py --out outputs/mission/webcam_quality.json

Videos: the ten of the live-against-file check (locked places, already scored) and the six demo clips.
Copy: at most 640x480, 15 frames a second, sensor noise (sigma 6, seed 42), dimmed by 15%, JPEG quality 40.
Fixed before the first run. The result describes how the frozen system behaves; nothing is chosen from it, and it is not
counted in the locked results. Each video is played at real speed as it is and as the copy, or, for the ten, compared with
the saved first playback. Finished videos are kept in --work.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from mission_locked_parity import CONFIG, SEED, pick, play  # noqa: E402


def webcam_copy(video: Path, out: Path) -> None:
    """Write the degraded copy of a video."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    scale = min(1.0, 640 / w, 480 / h)
    size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
    rate = min(15.0, fps)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), rate, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {out}")
    rng, n, due = np.random.default_rng(SEED), 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n / fps + 1e-6 >= due:
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32) * 0.85
            noisy = np.clip(small + rng.normal(0, 6, small.shape), 0, 255).astype(np.uint8)
            writer.write(cv2.imdecode(cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], cv2.IMREAD_COLOR))
            due += 1 / rate
        n += 1
    writer.release()


def alerts(live: dict) -> list[str]:
    """The kinds of alert that sounded (silent Watch notes left out)."""
    return sorted({i["module"] for i in live["incidents"] if i["level"] != "Watch"})


def main() -> None:
    from src.live.models import LiveModels

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--work", type=Path, default=ROOT / "cache/mission/webcam_quality")
    a = ap.parse_args()
    zones = json.loads((ROOT / "configs/cameras/caviar_lisbon_locked.json").read_text())
    videos = pick() + [("demo", v) for v in sorted((ROOT / "demo/clips").glob("[1-6]_*"))]
    models, rows = None, []
    for name, video in videos:
        work = a.work / video.stem
        work.mkdir(parents=True, exist_ok=True)
        saved = work / "row.json"
        if not saved.is_file():
            models = models or LiveModels(CONFIG)
            rules = next((r for k, r in zones.items() if video.stem.endswith(k)), None) if name == "lisbon" else None
            webcam_copy(video, work / "copy.avi")
            for sub in ("copy", "original"):
                (work / sub).mkdir(exist_ok=True)
            copy = play(work / "copy.avi", rules, work / "copy", models)
            before = ROOT / "cache/mission/locked_parity" / video.stem / "row.json"
            first = json.loads(before.read_text())["live"] if before.is_file() else play(video, rules, work / "original", models)
            saved.write_text(json.dumps({"set": name, "video": video.stem, "original": first, "copy": copy}))
        r = json.loads(saved.read_text())
        pairs = list(zip(r["original"]["windows"], r["copy"]["windows"]))
        rows.append({"set": r["set"], "video": r["video"], "alerts_original": alerts(r["original"]), "alerts_copy": alerts(r["copy"]),
                     "windows": [len(r["original"]["windows"]), len(r["copy"]["windows"])],
                     "max_difference": {k: round(max((abs((x[k] or 0) - (y[k] or 0)) for x, y in pairs), default=0.0), 4)
                                        for k in ("violence_score", "fall_score")},
                     "delay_median_s": round(statistics.median(w["delay_s"] for w in r["copy"]["windows"]), 3) if r["copy"]["windows"] else None})
        print(json.dumps(rows[-1]), flush=True)
    out = {"data_source": "ten locked-place videos already scored and six demo clips; webcam-like copies played live by the frozen app",
           "same_kinds_of_alert": sum(r["alerts_original"] == r["alerts_copy"] for r in rows), "videos": len(rows), "rows": rows}
    a.out.write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()

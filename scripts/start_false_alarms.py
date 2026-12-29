"""Do the short first looks raise more false violence alerts on normal footage?

Every 15 s of the normal MEVA tuning footage is treated as the start of a camera stream. Old schedule: windows 0-5 and
2.5-7.5 s. New: 0-2, 0-3, 0-5, 2.5-7.5 s. An alert needs two windows in a row at or above the limit.
Rule, set before running: the new schedule stays only if it raises no more alerts than the old one.

    python scripts/start_false_alarms.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.live.models import LiveModels

WINDOWS = [(0.0, 2.0), (0.0, 3.0), (0.0, 5.0), (2.5, 7.5)]
OUT = ROOT / "outputs/cycles/start_false_alarms.json"


def two_in_a_row(scores: list[float], limit: float) -> bool:
    return any(a >= limit and b >= limit for a, b in zip(scores, scores[1:]))


def main() -> None:
    models = LiveModels("configs/demo_final.yaml")
    limit = yaml.safe_load((ROOT / "configs/demo_final.yaml").read_text())["thresholds"]["violence_potential"]
    starts, old, new, over = 0, 0, 0, [0] * len(WINDOWS)
    for path in sorted((ROOT / "cache/normal/meva").glob("*.avi")):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        at = 0.0
        while at + 7.5 <= length:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(at * fps))
            frames = []
            for _ in range(round(7.5 * fps)):
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])), interpolation=cv2.INTER_AREA)
                              if frame.shape[1] > 1280 else frame)
            if len(frames) < round(7.4 * fps):
                break
            s = [float(models.violence(frames[round(a * fps):round(b * fps)])[0]) for a, b in WINDOWS]
            starts += 1
            over = [n + (v >= limit) for n, v in zip(over, s)]
            old += two_in_a_row(s[2:], limit)
            new += two_in_a_row(s, limit)
            at += 15.0
        cap.release()
        print(path.name, f"starts {starts}, old {old}, new {new}, windows over {over}", flush=True)
    OUT.write_text(json.dumps({"data_source": "MEVA normal activity, tuning files in cache/normal/meva", "starts": starts,
                               "limit": limit, "old_alerts": old, "new_alerts": new,
                               "windows_over_limit": {f"{a}-{b}": n for (a, b), n in zip(WINDOWS, over)},
                               "passes": new <= old}, indent=1))


if __name__ == "__main__":
    main()

"""Contact sheet of simulated clips with their exported labels drawn on, to check by eye.

    python scripts/synth/overlay.py --clips DIR/a.mp4 DIR/b.mp4 --out sheet.jpg [--per 5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=5, help="frames per clip, spread over the time the person is visible")
    a = ap.parse_args()
    sheet = []
    for clip in a.clips:
        meta = json.loads(clip.with_suffix(".json").read_text())
        rows = meta["frames"]
        busy = [i for i, r in enumerate(rows) if r["person"]]
        picks = [busy[int(k * (len(busy) - 1) / max(a.per - 2, 1))] for k in range(a.per - 1)] + [len(rows) - 1]
        cap, tiles = cv2.VideoCapture(str(clip)), []
        w, h = meta["size"]
        for i in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            frame = cap.read()[1]
            cv2.polylines(frame, [(np.array(meta["zone"]) * (w, h)).astype(int)], True, (0, 200, 255), 1)
            for key, colour in (("person", (0, 255, 0)), ("object", (0, 0, 255))):
                if rows[i][key]:
                    x0, y0, x1, y1 = (int(v) for v in rows[i][key])
                    cv2.rectangle(frame, (x0, y0), (x1, y1), colour, 1)
            cv2.putText(frame, f"{meta['kind']} {rows[i]['t']:.0f}s", (8, 20), 0, 0.6, (255, 255, 255), 2)
            tiles.append(cv2.resize(frame, (384, 216)))
        sheet.append(np.hstack(tiles))
    cv2.imwrite(a.out, np.vstack(sheet))


if __name__ == "__main__":
    main()

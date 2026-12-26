"""Threshold of the experimental theft watch on 5 s windows, as the live app runs it (development set, in-sample).

    python scripts/mission_shop_words.py --videos cache/locked/shop

The threshold flags at most 5% of the normal clips, a clip counting by its highest window. The sentences are the ones
fixed for rule S6-C and are not changed here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.mission_clip_theft import ORDINARY, THEFT  # noqa: E402
from src.experts.shop_words import SETTINGS, ShopWords  # noqa: E402
from src.features.windows import window_bounds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, type=Path)
    a = ap.parse_args()
    spec = {"theft_sentences": THEFT, "ordinary_sentences": ORDINARY, "threshold": 1.0}
    SETTINGS.write_text(json.dumps(spec))
    model = ShopWords("mps")
    labels, scores = [], []
    for video in sorted(a.videos.rglob("*.mp4")):
        cap, frames = cv2.VideoCapture(str(video)), []
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        while (got := cap.read())[0]:
            frames.append(got[1])
        cap.release()
        if len(frames) < 16:
            continue
        labels.append(int(video.parent.name.startswith("shoplift")))
        scores.append(max(model.score(frames[s:e]) for s, e in window_bounds(len(frames), fps)))
    y, s = np.array(labels), np.array(scores)
    normal = np.sort(s[y == 0])[::-1]
    limit = float(np.nextafter(normal[int(0.05 * len(normal))], 2.0))
    SETTINGS.write_text(json.dumps({
        "data_source": "MNNIT Shoplifting 2022, one staged lab shop (development, in-sample)", "threshold": limit,
        "clips": len(y), "caught": float((s[y == 1] >= limit).mean()), "false_alarms": float((s[y == 0] >= limit).mean()),
        "theft_sentences": THEFT, "ordinary_sentences": ORDINARY}, indent=1))
    print(SETTINGS.read_text())


if __name__ == "__main__":
    main()

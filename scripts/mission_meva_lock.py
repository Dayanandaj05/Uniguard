"""Pin the exact files of the final false-alarm set: MEVA cameras this project has never used (listing only).

The list is committed in docs/build/locked_meva_normal.txt before any training. Nothing is downloaded here.
Files are taken round-robin over the cameras, in name order, until the total passes TARGET_HOURS.
"""
from __future__ import annotations

import itertools
import re
import urllib.request
from pathlib import Path

BASE = "https://mevadata-public-01.s3.amazonaws.com/"
CAMERAS = ("G329", "G474", "G475", "G476", "G479", "G638", "G639")  # in no train, tune or earlier test list
TARGET_HOURS, MINUTES_PER_FILE = 11.0, 5.0  # an hour spare for short or unreadable files
OUT = Path(__file__).resolve().parents[1] / "docs" / "build" / "locked_meva_normal.txt"


def keys(prefix: str) -> list[str]:
    """Every object under a prefix (the listing comes in pages of 1000)."""
    found, token = [], ""
    while True:
        url = f"{BASE}?list-type=2&prefix={prefix}{token}"
        with urllib.request.urlopen(url, timeout=120) as reply:
            text = reply.read().decode()
        found += re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", text, re.S)
        more = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not more:
            return [k for k, size in found if k.endswith(".r13.avi") and int(size) > 20_000_000]
        token = "&continuation-token=" + urllib.parse.quote(more.group(1))


def main() -> None:
    every = keys("drops-123-r13/")
    by_camera = {c: sorted(k for k in every if f".{c}." in k) for c in CAMERAS}
    print({c: len(v) for c, v in by_camera.items()})
    order = [k for group in itertools.zip_longest(*by_camera.values()) for k in group if k]
    chosen = order[:int(TARGET_HOURS * 60 / MINUTES_PER_FILE)]
    OUT.write_text("\n".join(chosen) + "\n")
    print(len(chosen), "files, about", len(chosen) * MINUTES_PER_FILE / 60, "hours ->", OUT)


if __name__ == "__main__":
    main()

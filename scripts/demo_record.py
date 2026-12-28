"""Record one round of the running staff demo as an MP4, with eight screenshots.

    python scripts/demo_record.py [--url http://127.0.0.1:8700] [--out demo/backup]

A hidden browser shows the real Monitor screen; its pictures are saved with their times, so the video runs at true speed.
After the last scene it opens the fight's details and the Performance screen.
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

SHOTS = {0: ("1_normal", 40), 2: ("4_fall_alert", None), 3: ("5_calling_for_help", None), 4: ("6_zone_entry", None),
         5: ("7_missed_fall", 25), 1: ("2_violence_alert", None)}  # scene: (name, seconds into it, or None = at its alert)
WORDS = {1: "violence", 2: "fall", 3: "help", 4: "zone"}  # what the banner says when the scene's alert is up


def get(url: str) -> Any:
    return json.load(urllib.request.urlopen(url, timeout=10))


def status(page: Page) -> dict[str, Any]:
    """What the audience sees now: scene button and banner."""
    return page.evaluate("""() => ({scene: document.querySelector('#scene').textContent,
        banner: document.querySelector('.band').innerText})""")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8700")
    ap.add_argument("--out", type=Path, default=Path("demo/backup"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    frames: list[tuple[float, Path]] = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto(a.url)
        page.wait_for_timeout(1500)
        cdp = page.context.new_cdp_session(page)

        def keep(event: dict[str, Any]) -> None:
            path = Path(tmp) / f"{len(frames):06d}.jpg"
            path.write_bytes(base64.b64decode(event["data"]))
            frames.append((event["metadata"]["timestamp"], path))
            cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})

        cdp.on("Page.screencastFrame", keep)
        page.get_by_role("button", name="Reset (R)").click()
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 88, "everyNthFrame": 3})
        scene, since, taken = 0, time.monotonic(), set()
        while True:
            page.wait_for_timeout(300)
            seen = status(page)
            now = int(seen["scene"].split()[1]) - 1 if seen["scene"].startswith("Demo ") else scene
            if now != scene:
                if now == 0:
                    break
                scene, since = now, time.monotonic()
            name, at = SHOTS[scene]
            alert = WORDS.get(scene, "-") in seen["banner"].lower()
            if name not in taken and time.monotonic() - since > (at or 6) and (at or alert):
                page.wait_for_timeout(1500)
                page.screenshot(path=a.out / f"{name}.png")
                taken.add(name)
        fight = next(r for r in get(f"{a.url}/api/incidents") if r["module"] == "Violence")
        for target, name, wait in ((f"incident/{fight['id']}", "3_violence_details", 9), ("performance", "8_performance", 9)):
            page.evaluate(f"location.hash = '{target}'")
            page.wait_for_timeout(wait * 1000)
            page.screenshot(path=a.out / f"{name}.png")
        cdp.send("Page.stopScreencast")
        browser.close()
        listing = Path(tmp) / "frames.txt"
        ends = [t for t, _ in frames[1:]] + [frames[-1][0] + 1.0]
        listing.write_text("".join(f"file '{f}'\nduration {max(e - t, 0.001):.4f}\n" for (t, f), e in zip(frames, ends)))
        video = a.out / "uniguard_demo.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-vf", "fps=15,format=yuv420p",
                        "-c:v", "libx264", "-crf", "24", "-preset", "medium", "-movflags", "+faststart", str(video)], check=True)
    print("frames", len(frames), "screenshots", sorted(taken))
    for f in sorted(a.out.iterdir()):
        print(f"{f.stat().st_size / 1e6:7.2f} MB  {f.resolve()}")


if __name__ == "__main__":
    main()

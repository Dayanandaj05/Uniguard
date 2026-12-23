"""Record the backup demo video: the live screens watching replayed demo clips (a real run, nothing staged).

    python scripts/record_demo.py --out demo/recording_live
"""
from __future__ import annotations

import argparse
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PARTS = [("1_fall", "demo/clips/2_fall_in_a_coffee_room.mp4"), ("2_violence", "demo/clips/1_violence_in_a_cafe.avi")]
SIZE = {"width": 1280, "height": 720}


def record(browser, name: str, clip: str, out: Path, port: int) -> None:
    url = f"http://127.0.0.1:{port}"
    store = ROOT / "cache" / "build" / "record" / name
    shutil.rmtree(store, ignore_errors=True)
    server = subprocess.Popen([sys.executable, "-u", "scripts/live.py", "--source", f"file:{clip}", "--loop",
                               "--port", str(port), "--out", str(store)], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(url, timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        context = browser.new_context(viewport=SIZE, record_video_dir=str(out / "tmp"), record_video_size=SIZE)
        page = context.new_page()
        page.goto(url)
        expect(page.locator("#ack")).to_be_visible(timeout=60000)
        page.wait_for_timeout(6000)
        page.locator("#t-blur").check()
        if name == "2_violence":
            page.locator("#t-heat").check()
        page.wait_for_timeout(6000)
        page.locator("#ack").click()
        page.wait_for_timeout(5000)
        page.get_by_role("link", name="Open details").click()
        expect(page.get_by_text("Clip from 5 seconds before")).to_be_visible(timeout=30000)
        page.locator("video").click()
        page.wait_for_timeout(11000)
        page.mouse.wheel(0, 500)
        page.wait_for_timeout(3000)
        for screen in ("Incidents", "Performance", "System"):
            page.get_by_role("link", name=screen, exact=True).click()
            page.wait_for_timeout(5000)
        video = page.video
        context.close()
        video.save_as(out / f"{name}.webm")
    finally:
        server.send_signal(signal.SIGINT)  # the process started above
        server.wait(timeout=60)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="demo/recording_live")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for i, (name, clip) in enumerate(PARTS):
            record(browser, name, clip, out, 8721 + i)
            print(f"recorded {name}", flush=True)
    shutil.rmtree(out / "tmp", ignore_errors=True)


if __name__ == "__main__":
    main()

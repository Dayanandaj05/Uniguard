"""Drive the operator screens with the real engine watching a replayed video, and screenshot what happens.

    python scripts/ui_real_check.py VIDEO --out cache/build/ui_real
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
URL = "http://127.0.0.1:8711"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default="cache/build/ui_real")
    a = ap.parse_args()
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    server = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts" / "live.py"), "--source", f"file:{a.video}",
                               "--loop", "--port", "8711", "--out", str(out / "store")],
                              stdout=(out / "server.log").open("w"), stderr=subprocess.STDOUT)
    errors: list[str] = []
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(URL, timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        with sync_playwright() as p:
            page = p.chromium.launch().new_page(viewport={"width": 1280, "height": 720})
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            start = time.monotonic()

            def shot(name: str) -> None:
                page.screenshot(path=str(out / f"{name}.png"))
                print(f"{time.monotonic() - start:6.1f} s  {name}: {page.locator('#band-title').inner_text()}", flush=True)

            page.goto(URL)
            shot("1_opened")
            expect(page.locator("#ack")).to_be_visible(timeout=60000)
            shot("2_first_incident")
            for box in ("#t-skeleton", "#t-heat", "#t-blur"):
                page.locator(box).check()
            page.wait_for_timeout(5000)
            shot("3_layers")
            page.locator("#ack").click()
            expect(page.locator("#ack")).to_have_text("Acknowledged")
            page.wait_for_timeout(8000)
            page.get_by_role("link", name="Open details").click()
            expect(page.get_by_text("Clip from 5 seconds before")).to_be_visible(timeout=20000)
            page.wait_for_timeout(2000)
            page.locator("video").click()
            page.wait_for_timeout(2500)
            shot("4_detail")
            page.get_by_role("link", name="System").click()
            page.wait_for_timeout(2000)
            page.screenshot(path=str(out / "5_system.png"), full_page=True)
            page.get_by_role("link", name="Review recording").click()
            expect(page.locator("#r-file")).to_be_disabled()
            shot("6_review_refused")
    finally:
        began = time.monotonic()
        server.send_signal(signal.SIGINT)  # the process started above
        server.wait(timeout=60)
        print(f"server stopped in {time.monotonic() - began:.1f} s with code {server.returncode}")
    print(f"{len(errors)} console errors", errors[:5])


if __name__ == "__main__":
    main()

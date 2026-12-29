"""Screenshots of the running app's screens, for comparing with docs/ui/stitch. The app must already be running.

    python scripts/ui_shots.py URL OUT_DIR [WIDTHxHEIGHT] [light|dark]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

SHOTS = [("normal", 0, 14), ("violence", 1, 20), ("fall", 2, 24), ("help", 3, 14), ("zone", 4, 26)]


def play(url: str, scene: int) -> None:
    body = json.dumps({"scene": scene}).encode()
    urllib.request.urlopen(urllib.request.Request(f"{url}/api/demo", body, {"Content-Type": "application/json"}))


def main() -> None:
    url, out = sys.argv[1], Path(sys.argv[2])
    width, height = (int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "1440x900").split("x"))
    theme = sys.argv[4] if len(sys.argv) > 4 else "light"
    out.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.add_init_script(f"localStorage.setItem('theme', '{theme}')")
        page.goto(url)
        for name, scene, wait in SHOTS:
            play(url, scene)
            start = time.time()
            while time.time() - start < wait:
                page.wait_for_timeout(1000)
                if name != "normal" and page.locator("#state").get_attribute("data-kind") in ("critical", "potential"):
                    page.wait_for_timeout(3500)  # the evidence pictures are written a few seconds after the alert
                    break
            page.screenshot(path=out / f"{name}.png")
            print(name, "|", page.locator("#state-title").inner_text(), "|", page.locator("#state-sub").inner_text(),
                  f"| after {time.time() - start:.0f} s")
        page.get_by_role("link", name="Incidents").click()
        page.wait_for_timeout(1500)
        page.screenshot(path=out / "incidents.png")
        browser.close()
    print("errors:", errors[:5] if errors else "none")


if __name__ == "__main__":
    main()

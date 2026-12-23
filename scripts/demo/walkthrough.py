"""Drive the running dashboard in headless Chromium: screenshots of every screen and a screen recording.

    python scripts/demo/walkthrough.py --port 8501      # dashboard already running
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("demo/recording")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8501")
    ap.add_argument("--clips", type=int, nargs="*", default=[1, 2, 3, 6])
    ap.add_argument("--out", default="demo/recording")
    a = ap.parse_args()
    global OUT
    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1366, "height": 860}, record_video_dir=str(OUT),
                                  record_video_size={"width": 1366, "height": 860})
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"http://127.0.0.1:{a.port}")
        page.get_by_text("Live analysis").wait_for(timeout=60000)
        shot = lambda n: page.screenshot(path=str(OUT / f"{n}.png"), full_page=True)
        tab = lambda name: page.get_by_role("tab", name=name).click()
        shot("00_start")
        for n in a.clips:
            tab("Live analysis")
            page.locator("[data-testid='stSelectbox']").first.click()
            name = sorted(Path("demo/clips").glob(f"{n}_*"))[0].stem.replace("_", " ")
            page.get_by_role("option", name=name).click()
            page.wait_for_timeout(1500)
            try:
                page.get_by_role("button", name="Analyse").click(timeout=20000)
            except Exception:
                shot(f"fail_{n}")
                b = page.get_by_role("button", name="Analyse")
                print("button", b.count(), b.first.is_visible(), b.first.is_enabled(), b.first.bounding_box())
                raise
            page.wait_for_timeout(1500)
            page.locator("[data-testid='stProgress']").wait_for(state="hidden", timeout=180000)
            page.get_by_text("Windows and run details").wait_for(timeout=60000)
            page.wait_for_timeout(5000)
            shot(f"{n:02d}_live")
            tab("Alert details")
            page.wait_for_timeout(4000)
            shot(f"{n:02d}_details")
        tab("Results")
        page.wait_for_timeout(2500)
        shot("results")
        tab("How it works")
        page.wait_for_timeout(3500)
        shot("how_it_works")
        tab("Review")
        page.wait_for_timeout(4000)
        page.screenshot(path=str(OUT / "review.png"))
        tab("Live analysis")
        page.get_by_role("button", name="Show recorded run").click()
        page.get_by_text("Recorded run:").wait_for(timeout=30000)
        page.wait_for_timeout(4000)
        shot("recorded_run")
        video = page.video.path()
        exceptions = page.locator("[data-testid='stException']").count()
        ctx.close()
        browser.close()
    shutil.move(video, OUT / "walkthrough.webm")
    print("page errors:", errors, "| exception boxes:", exceptions)


if __name__ == "__main__":
    main()

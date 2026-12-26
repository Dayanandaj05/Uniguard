"""Press every control of the real app once, in a headless browser, with the frozen models (Sprint 8, step 6).

    python scripts/mission_controls.py --out outputs/mission/controls.json [--shots cache/mission/controls]

Three parts: a camera (a looped demo clip), a session without a camera (reviewing recordings), and start-up mistakes on
the command line. Settings and incidents go to a temporary folder, so a real camera's zones are not touched.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

import yaml

ROOT = Path(__file__).resolve().parents[1]
PORT = 8714
URL = f"http://127.0.0.1:{PORT}"
RESULTS: list[dict] = []


def check(name: str, do: Callable[[], object]) -> bool:
    """Run one check; a failure is recorded, and the rest still run."""
    try:
        note = do()
        ok = note is not False
        RESULTS.append({"check": name, "ok": ok, "note": note if isinstance(note, str) else ""})
    except Exception as err:
        ok = False
        RESULTS.append({"check": name, "ok": False, "note": f"{type(err).__name__}: {str(err)[:300]}",
                        "where": traceback.format_exc().splitlines()[-4:-1]})
    print("ok  " if ok else "FAIL", name, RESULTS[-1]["note"][:160].replace("\n", " "), flush=True)
    return ok


def until(page, script: str, timeout_ms: int) -> None:
    """Wait until a script is true. (Playwright's own wait needs eval, which the app's security policy forbids.)"""
    end = time.monotonic() + timeout_ms / 1000
    while not page.evaluate(script):
        if time.monotonic() > end:
            raise TimeoutError(f"not true after {timeout_ms} ms: {script}")
        page.wait_for_timeout(100)


class App:
    """The app started the way a person starts it."""

    def __init__(self, work: Path, *args: str) -> None:
        env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "YOLO_OFFLINE": "true"}
        self.log = (work / "app.log").open("a")
        self.process = subprocess.Popen(["scripts/live.sh", "--port", str(PORT), "--config", str(work / "live.yaml"), *args],
                                        cwd=ROOT, stdout=self.log, stderr=self.log, env=env)
        for _ in range(180):
            try:
                urllib.request.urlopen(URL + "/", timeout=2)
                return
            except OSError:
                if self.process.poll() is not None:
                    raise RuntimeError((work / "app.log").read_text()[-600:])
                time.sleep(0.5)
        raise RuntimeError("the app did not start in 90 s")

    def stop(self) -> int:
        self.process.send_signal(signal.SIGINT)
        code = self.process.wait(60)
        self.log.close()
        return code


def camera_part(page, work: Path, shots: Path) -> None:
    from playwright.sync_api import expect

    clip = ROOT / "demo/clips/1_violence_in_a_cafe.avi"
    args = ("--source", f"file:{clip}", "--loop")
    app = App(work, *args)
    toast = page.locator("#toast")
    rules = lambda: json.load(urllib.request.urlopen(URL + "/api/camera/rules"))

    def said(text: str) -> None:
        expect(toast).to_have_text(text, timeout=6000)

    page.goto(URL)
    check("monitor: a violence alert reaches the status band",
          lambda: expect(page.locator("#band-title")).to_contain_text("iolence on", timeout=60000))
    check("monitor: live picture is shown", lambda: until(page, "document.getElementById('live').naturalWidth > 0", 10000))
    for box in ("t-skeleton", "t-heat", "t-blur"):
        def flip(box: str = box) -> bool:
            before = page.is_checked("#" + box)
            page.click("#" + box)
            until(page, "document.getElementById('live').naturalWidth > 0", 8000)
            flag = {"t-skeleton": "skeleton", "t-heat": "heat", "t-blur": "blur"}[box]
            return page.is_checked("#" + box) != before and f"{flag}={int(not before)}" in page.get_attribute("#live", "src")
        check(f"monitor: layer {box} switches and the picture carries on", flip)
    page.screenshot(path=shots / "monitor.png")

    def sound() -> bool:
        first = page.inner_text("#sound")
        page.click("#sound")
        second = page.inner_text("#sound")
        page.keyboard.press("m")
        return first != second and page.inner_text("#sound") == first
    check("header: sound by button and by key M", sound)

    def theme() -> bool:
        get = lambda: page.evaluate("document.documentElement.dataset.theme")
        first = get()
        page.click("#theme")
        changed = get() != first
        page.click("#theme")
        return changed and get() == first
    check("header: theme switches and switches back", theme)

    def full() -> bool:
        page.click("#full")
        until(page, "document.fullscreenElement !== null", 4000)
        page.keyboard.press("f")
        until(page, "document.fullscreenElement === null", 4000)
        return True
    check("header: full screen by button, left by key F", full)

    def acknowledge() -> None:
        page.locator("#ack").wait_for(timeout=20000)
        page.keyboard.press("a")
        expect(page.locator("#ack")).to_have_text("Acknowledged", timeout=6000)
    check("monitor: acknowledge by key A", acknowledge)
    check("monitor: open details", lambda: (page.click("text=Open details"),
                                            expect(page.locator("#screen-incidents h1")).to_contain_text("iolence")) and None)

    def evidence() -> str:
        for _ in range(30):
            again = page.locator("text=Check again")
            if not again.count():
                break
            again.click()
            page.wait_for_timeout(1000)
        until(page, "document.querySelector('#screen-incidents video')?.readyState >= 1", 15000)
        broken = page.evaluate("[...document.querySelectorAll('#screen-incidents img')].filter(i => i.complete && !i.naturalWidth).length")
        assert not broken, f"{broken} pictures do not load"
        return ", ".join(page.locator("#screen-incidents figcaption").all_inner_texts())
    check("incident: clip and pictures load", evidence)
    page.screenshot(path=shots / "incident.png", full_page=True)
    for button, word in (("Confirm", "Saved as confirmed."), ("False alarm", "Saved as a false alarm.")):
        check(f"incident: {button}", lambda b=button, w=word: (page.click(f"button:has-text('{b}')"), said(w)) and None)
    check("incident: back to the list", lambda: (page.click("text=Back to incidents"),
                                                 page.locator("table.rows tbody tr").first.wait_for()) and None)

    def filters() -> str:
        seen = []
        for name in ("module", "level", "review"):
            values = page.eval_on_selector(f"#f-{name}", "s => [...s.options].map(o => o.value)")
            for value in values[1:] + [""]:
                page.select_option(f"#f-{name}", value)
                page.wait_for_timeout(250)
                want = json.load(urllib.request.urlopen(f"{URL}/api/incidents?" + urllib.parse.urlencode({name: value} if value else {})))
                assert page.locator("table.rows tbody tr").count() == len(want), (name, value)
                seen.append(value or "All")
        return f"{len(seen)} choices"
    check("incidents: every filter choice shows the matching rows", filters)

    page.click("text=Camera setup")
    canvas = page.locator("canvas.setup-canvas")
    canvas.wait_for()
    page.wait_for_timeout(800)

    def corners(points: tuple) -> None:
        for fx, fy in points:
            box = canvas.bounding_box()
            canvas.click(position={"x": fx * box["width"], "y": fy * box["height"]})

    def too_few() -> None:
        corners(((0.1, 0.1), (0.9, 0.1), (0.9, 0.9)))
        page.click("text=Undo corner")
        page.fill("#z-name", "Two corners")
        page.click("text=Save zone")
        said("Click at least three corners on the picture first.")
        page.click("text=Start again")
        assert not rules()["zones"]
    check("setup: undo, start again, and a zone with two corners is refused", too_few)

    def zone() -> None:
        corners(((0.02, 0.02), (0.98, 0.02), (0.98, 0.98), (0.02, 0.98)))
        page.fill("#z-name", "Whole room")
        page.check("#z-entry")
        page.fill("#z-loiter", "3")
        page.fill("#z-from", "00:00")
        page.fill("#z-to", "00:01")
        page.click("text=Save zone")
        page.locator("li", has_text="Whole room").wait_for()
        z = rules()["zones"][0]
        assert (z["name"], z["entry"], z["loiter_s"], z["hours"], len(z["polygon"])) == ("Whole room", True, 3, [["00:00", "00:01"]], 4), z
    check("setup: a zone with entry, staying and hours is saved", zone)
    page.screenshot(path=shots / "setup.png", full_page=True)
    check("setup: refresh picture keeps the zone", lambda: (page.click("text=Refresh picture"), page.wait_for_timeout(800),
                                                            page.locator("li", has_text="Whole room").wait_for()) and None)

    def movers() -> bool:
        before = rules()["movers"]
        page.click("text=High or distant camera")
        page.wait_for_timeout(600)
        return rules()["movers"] != before
    check("setup: high or distant camera", movers)
    for name, key, values in (("sense", "sensitivity", ("quiet", "sensitive", "balanced")),
                              ("suspicious", "suspicious", ("person", "shop", "off"))):
        for value in values:
            def choose(name: str = name, key: str = key, value: str = value) -> bool:
                page.select_option("#" + name, value)
                page.wait_for_timeout(1500)
                return rules()[key] == value
            check(f"setup: {key} = {value}", choose)

    def objects() -> None:
        page.fill("#o-left", "10")
        page.fill("#o-removed", "12")
        page.click("text=Save object rules")
        said("Object rules saved.")
        now = rules()
        assert (now["left_object_s"], now["removed_object_s"]) == (10, 12), now
        page.fill("#o-left", "")
        page.fill("#o-removed", "")
        page.click("text=Save object rules")
        page.wait_for_timeout(600)
        assert rules()["left_object_s"] is None
    check("setup: object rules on and off", objects)

    def kinds() -> str:
        for _ in range(60):
            found = {r["module"] for r in json.load(urllib.request.urlopen(URL + "/api/incidents"))}
            if {"After hours", "Loitering"} <= found or {"After hours", "Zone entry"} <= found:
                break
            time.sleep(1)
        assert "After hours" in found, found
        return ", ".join(sorted(found))
    check("rules: the drawn zone raises alerts in the running app", kinds)

    def remove() -> bool:
        page.click("li >> text=Remove")
        page.locator("text=No zones yet").wait_for()
        return not rules()["zones"]
    check("setup: remove the zone", remove)

    def refused() -> None:
        page.click("text=Review recording")
        page.locator("text=A camera is being watched").wait_for()
        assert page.is_disabled("#r-file")
    check("review: refused while a camera is watched", refused)
    for name, words in (("Performance", ("On footage kept apart from training", "HARE", "MEVA", "What each function can be trusted with")),
                        ("System", ("Workers", "Models loaded", "Storage", "Alert settings"))):
        def shown(name: str = name, words: tuple = words) -> None:
            page.click(f"nav >> text={name}")
            for w in words:
                page.locator(f"#screen-{name.lower()} >> text={w}").first.wait_for(timeout=8000)
        check(f"{name}: every section is there", shown)
        page.screenshot(path=shots / f"{name.lower()}.png", full_page=True)
    page.click("nav >> text=Monitor")
    code = app.stop()
    check("the app stops on Ctrl+C", lambda: f"exit code {code}")
    check("monitor: a stopped app shows No connection, never normal",
          lambda: expect(page.locator("#band-title")).to_have_text("No connection to UniGuard", timeout=10000))
    page.screenshot(path=shots / "disconnected.png")
    app = App(work, *args)
    check("monitor: reconnects by itself", lambda: expect(page.locator("#link")).to_have_text("Connected", timeout=15000))
    check("incidents and their review survive a restart",
          lambda: any(r["review"] == "false alarm" for r in json.load(urllib.request.urlopen(URL + "/api/incidents"))))
    app.stop()


def review_part(page, work: Path, shots: Path) -> None:
    from playwright.sync_api import expect

    app = App(work)
    page.goto(URL)
    check("no camera: the band says so", lambda: expect(page.locator("#band-title")).to_have_text("No camera connected", timeout=10000))
    check("no camera: camera setup explains itself", lambda: (page.click("text=Camera setup"), page.wait_for_timeout(1000),
          page.locator("#screen-setup p").first.wait_for(), page.locator("#screen-setup").inner_text()[:160])[-1])
    page.click("text=Review recording")
    page.locator("#r-file").wait_for()
    (work / "notes.txt").write_text("not a video")
    (work / "broken.mp4").write_bytes(b"\x00\x01garbage" * 500)
    (work / "empty.mp4").write_bytes(b"")

    def send(path: Path) -> None:
        page.locator("#r-file").wait_for()
        page.set_input_files("#r-file", str(path))
        page.click("#r-go")

    check("review: a text file is refused", lambda: (send(work / "notes.txt"), expect(page.locator("#toast")).to_contain_text("Use a video file")) and None)
    check("review: an empty file is refused", lambda: (send(work / "empty.mp4"), expect(page.locator("#toast")).to_contain_text("The file is empty")) and None)

    def broken() -> str:
        send(work / "broken.mp4")
        page.locator("h2", has_text="broken.mp4").wait_for()
        until(page, "!document.querySelector('#screen-review progress')", 120000)
        text = page.locator("#screen-review .block").first.inner_text()
        assert "Traceback" not in text and str(ROOT) not in text
        return text
    check("review: a broken video gives a plain message", broken)

    def cancel() -> None:
        send(ROOT / "demo/clips/3_suspicious_activity_in_a_shop.mp4")
        page.click("#r-cancel", timeout=15000)
        page.locator("text=was cancelled").wait_for(timeout=15000)
    check("review: cancel", cancel)

    def good() -> str:
        send(ROOT / "demo/clips/1_violence_in_a_cafe.avi")
        page.locator("#screen-review .moments").wait_for(timeout=240000)
        until(page, "document.querySelector('#screen-review video')?.readyState >= 1", 20000)
        page.locator("#screen-review .moments button").first.click()
        segments = page.locator("#screen-review .segments button")
        if segments.count():
            segments.first.click()
        return page.locator("#screen-review .moments h2").inner_text() + f", {segments.count()} segments to review"
    check("review: a fight clip is analysed; moments and segments jump in the video", good)
    page.screenshot(path=shots / "review.png", full_page=True)
    app.stop()


def start_mistakes(work: Path) -> None:
    def fails(*args: str) -> str:
        r = subprocess.run(["scripts/live.sh", "--port", str(PORT), *args], cwd=ROOT, capture_output=True, text=True, timeout=120)
        text = (r.stdout + r.stderr).strip()
        assert r.returncode != 0 and "Traceback" not in text, text[-400:]
        return text.splitlines()[-1]
    check("start: a missing video file", lambda: fails("--source", "file:/nowhere/clip.mp4"))
    check("start: an unknown kind of source", lambda: fails("--source", "banana:1"))
    check("start: a missing model file", lambda: fails("--source", "file:demo/clips/4_normal_at_home.mp4", "--models", "configs/none.yaml"))


def main() -> None:
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shots", type=Path, default=ROOT / "cache/mission/controls")
    a = ap.parse_args()
    a.shots.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        work = Path(tmp)
        cfg = yaml.safe_load((ROOT / "configs/live.yaml").read_text())
        cfg["camera"]["rules"] = str(work / "camera.json")
        cfg["storage"]["folder"] = str(work / "store")
        (work / "live.yaml").write_text(yaml.safe_dump(cfg))
        browser = p.chromium.launch()
        for part in (camera_part, review_part):
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            page.set_default_timeout(10000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            check(f"{part.__name__} ran to its end", lambda: part(page, work, a.shots))
            page.close()
            subprocess.run(["pkill", "-f", f"scripts/live.py --port {PORT}"])  # only this script's own app
            time.sleep(3)
        browser.close()
        start_mistakes(work)
    check("no script error in the browser", lambda: "none" if not errors else (_ for _ in ()).throw(AssertionError(errors[:3])))
    out = {"data_source": "the real app (scripts/live.sh, frozen models) driven in headless Chromium",
           "checks": len(RESULTS), "failed": [r["check"] for r in RESULTS if not r["ok"]], "results": RESULTS}
    a.out.write_text(json.dumps(out, indent=1))
    print(len(RESULTS), "checks,", len(out["failed"]), "failed")


if __name__ == "__main__":
    main()

"""Every control of the operator screens, driven in a real headless browser against the stand-in camera."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.web_fake import Served

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            chromium = p.chromium.launch()
        except sync_api.Error as exc:
            pytest.skip(f"no browser installed: {exc}")
        yield chromium
        chromium.close()


@pytest.fixture()
def served(tmp_path: Path):
    s = Served(tmp_path).start()
    yield s
    s.stop()


@pytest.fixture()
def page(browser):
    context = browser.new_context(viewport={"width": 1280, "height": 720})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.errors = errors
    yield page
    context.close()


def test_status_band_follows_the_camera_and_never_shows_normal_when_offline(served: Served, page) -> None:
    page.goto(served.url)
    title, band = page.locator("#band-title"), page.locator("#band")
    expect(title).to_have_text("Nothing detected")
    n = served.add_incident()
    served.show("LIVE", "Critical", n)
    expect(title).to_have_text("Violence on Camera 1")
    expect(band).to_have_class(re.compile("critical"))
    for state, text in (("OFFLINE", "Camera offline"), ("FROZEN", "Picture frozen"), ("BLACK", "Picture is black"),
                        ("STARTING", "Starting"), ("ENDED", "Recording ended")):
        served.show(state, "Normal")
        expect(title).to_have_text(text)
        expect(band).not_to_have_class(re.compile(r"\bok\b"))
    served.show("OFFLINE")
    expect(page.locator("#live")).to_be_hidden()
    assert not page.errors


def test_disconnect_then_reconnect(served: Served, page) -> None:
    page.goto(served.url)
    expect(page.locator("#band-title")).to_have_text("Nothing detected")
    served.stop()
    expect(page.locator("#band-title")).to_have_text("No connection to UniGuard", timeout=8000)
    expect(page.locator("#link")).to_have_text("Disconnected")
    expect(page.locator("#live")).to_be_hidden()
    served.start()
    expect(page.locator("#band-title")).to_have_text("Nothing detected", timeout=8000)


def test_acknowledge_by_button_key_double_click_and_refresh(served: Served, page) -> None:
    n = served.add_incident()
    served.show("LIVE", "Critical", n)
    page.goto(served.url)
    page.locator("#ack").dblclick()
    expect(page.locator("#ack")).to_have_text("Acknowledged")
    first = served.store.get(n)["acknowledged_at"]
    page.reload()
    expect(page.locator("#ack")).to_be_disabled()
    assert served.store.get(n)["acknowledged_at"] == first
    m = served.add_incident("Distress", "Critical", "fall")
    served.show("LIVE", "Critical", m)
    expect(page.locator("#ack")).to_have_text("Acknowledge (A)")
    page.keyboard.press("a")
    expect(page.locator("#ack")).to_have_text("Acknowledged")
    assert served.store.get(m)["acknowledged_at"] and not page.errors


def test_a_long_list_of_tracker_ids_is_shortened(served: Served, page) -> None:
    n = served.add_incident(person="30,27,61,64,95")
    served.show("LIVE", "Critical", n)
    page.goto(served.url)
    expect(page.locator("#current")).to_contain_text("ID 30, 27, 61 and 2 more tracker IDs")


def test_two_tabs_see_the_same_thing(served: Served, page) -> None:
    other = page.context.new_page()
    n = served.add_incident()
    served.show("LIVE", "Critical", n)
    page.goto(served.url)
    other.goto(served.url)
    page.locator("#ack").click()
    expect(other.locator("#ack")).to_have_text("Acknowledged")


def test_header_controls_and_layer_toggles_are_remembered(served: Served, page) -> None:
    page.goto(served.url)
    page.locator("#theme").click()
    page.locator("#sound").click()
    page.locator("#t-skeleton").check()
    page.locator("#t-blur").check()
    expect(page.locator("#live")).to_have_attribute("src", re.compile("skeleton=1.*blur=1"))
    page.reload()
    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    expect(page.locator("#sound")).to_have_text("Sound on")
    expect(page.locator("#t-skeleton")).to_be_checked()
    page.keyboard.press("m")
    expect(page.locator("#sound")).to_have_text("Sound off")
    page.locator("#full").click()
    expect(page.locator("html:fullscreen")).to_have_count(1)
    page.keyboard.press("f")
    expect(page.locator("html:fullscreen")).to_have_count(0)
    assert not page.errors


def test_navigation_filters_and_review_of_an_incident(served: Served, page) -> None:
    served.add_incident("Distress", "Critical", "fall")
    n = served.add_incident()
    page.goto(served.url)
    for name, heading in (("Incidents", "Incidents"), ("Performance", "Performance"), ("System", "System"),
                          ("Review recording", "Review a recording")):
        page.get_by_role("link", name=name, exact=True).click()
        expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible()
    assert "null" not in page.locator("main").inner_text()
    page.get_by_role("link", name="Performance").click()
    expect(page.locator("#screen-performance")).to_contain_text("96.5%")
    assert "null" not in page.locator("#screen-performance").inner_text()
    page.get_by_role("link", name="Incidents").click()
    rows = page.locator("table.rows tbody tr")
    expect(rows).to_have_count(2)
    page.locator("#f-module").select_option("Violence")
    expect(rows).to_have_count(1)
    page.locator("#f-review").select_option("confirmed")
    expect(page.locator("#screen-incidents")).to_contain_text("No incident matches")
    page.locator("#f-review").select_option("")
    page.locator("#f-level").select_option("Critical")
    rows.get_by_role("link").click()
    page.get_by_role("button", name="False alarm").dblclick()
    expect(page.get_by_role("button", name="False alarm")).to_have_attribute("aria-pressed", "true")
    assert served.store.get(n)["review"] == "false alarm"
    page.get_by_role("button", name="Confirm").click()
    expect(page.get_by_role("button", name="Confirm")).to_have_attribute("aria-pressed", "true")
    page.reload()
    expect(page.locator("#screen-incidents")).to_contain_text("Confirm")
    page.goto(f"{served.url}/#incident/999")
    expect(page.locator("#screen-incidents")).to_contain_text("There is no incident")


def test_every_figure_on_the_performance_screen_comes_from_the_results_file(served: Served, page) -> None:
    source = json.loads((Path(__file__).resolve().parents[1] / "configs" / "demo_results_new.json").read_text())
    measured = {f"{100 * r[k]:.1f}%" for r in source["rows"] for k in ("recall", "false_alarm_rate", "accuracy")
                if isinstance(r.get(k), (int, float))}
    page.goto(f"{served.url}/#performance")
    shown = page.locator("#screen-performance .figures strong")
    expect(shown.first).to_be_visible()
    assert len(shown.all_inner_texts()) == 6 and set(shown.all_inner_texts()) <= measured  # violence and falls; suspicious activity is off
    live = json.loads((Path(__file__).resolve().parents[1] / "docs" / "build" / "fall_stage6.json").read_text())["live"]
    expect(page.locator(".as-live")).to_contain_text(f"catches {100 * live['cauca']['recall']:.1f}%")
    expect(page.locator(".as-live")).to_contain_text(f"on {100 * live['cauca']['false_alarm_rate']:.1f}% of normal")


def test_review_upload_progress_cancel_and_bad_files(tmp_path: Path, page) -> None:
    served = Served(tmp_path / "review", camera=False).start()
    try:
        served.jobs.step_s = 3
        video = {"name": "a.mp4", "mimeType": "video/mp4", "buffer": b"x" * 200}
        page.goto(f"{served.url}/#review")
        go = page.locator("#r-go")
        expect(go).to_be_disabled()
        page.locator("#r-file").set_input_files(video)
        go.dblclick()
        expect(page.locator("progress")).to_be_visible()
        assert len(served.jobs.jobs) == 1
        page.reload()
        expect(page.locator("progress")).to_be_visible()
        page.locator("#r-cancel").click()
        expect(page.locator("#screen-review")).to_contain_text("was cancelled")
        page.locator("#r-file").set_input_files(video | {"name": "broken.mp4", "buffer": b"x"})
        go.click()
        expect(page.locator("#screen-review")).to_contain_text("this file is not a video", timeout=15000)
        page.locator("#r-file").set_input_files(video | {"name": "notes.txt"})
        go.click()
        expect(page.locator("#toast")).to_contain_text("Use a video file")
        served.jobs.step_s = 0.05
        page.locator("#r-file").set_input_files(video)
        go.click()
        expect(page.locator("#screen-review")).to_contain_text("1 flagged moment", timeout=15000)
    finally:
        served.stop()


def test_drawing_a_zone_on_the_camera_picture(served: Served, page) -> None:
    page.goto(served.url + "/#setup")
    canvas = page.locator("canvas.setup-canvas")
    canvas.wait_for()
    page.wait_for_timeout(500)  # the still picture arrives and the screen is drawn again
    box = canvas.bounding_box()
    for fx, fy in ((0.2, 0.5), (0.8, 0.5), (0.8, 0.9), (0.2, 0.9)):
        canvas.click(position={"x": fx * box["width"], "y": fy * box["height"]})
    page.fill("#z-name", "Doorway")
    page.check("#z-entry")
    page.fill("#z-loiter", "20")
    page.click("text=Save zone")
    page.locator("li", has_text="Doorway").wait_for()
    zone = served.engine.rules.rules.zones[0]
    assert (zone.name, zone.entry, zone.loiter_s, len(zone.polygon)) == ("Doorway", True, 20, 4)
    page.screenshot(path="cache/mission/setup.png", full_page=True)
    page.click("li >> text=Remove")
    page.locator("text=No zones yet").wait_for()
    assert not served.engine.rules.rules.zones


def test_distress_signs_can_be_switched_and_timed(served: Served, page) -> None:
    page.goto(served.url + "/#setup")
    expect(page.locator("#s-help")).to_be_checked()
    page.locator("#s-protective").uncheck()
    expect(page.locator("#s-protective-time")).to_be_disabled()
    page.locator("#s-down-time").fill("20")
    page.locator("#s-down-time").press("Tab")
    expect(page.locator("#toast")).to_contain_text("Saved")
    page.reload()
    expect(page.locator("#s-down-time")).to_have_value("20")
    expect(page.locator("#s-protective")).not_to_be_checked()
    page.locator("#s-help-time").fill("1")  # below the shortest time allowed: refused by the form, nothing is sent
    page.locator("#s-help-time").press("Tab")
    page.reload()
    expect(page.locator("#s-help-time")).to_have_value("2")
    assert not page.errors

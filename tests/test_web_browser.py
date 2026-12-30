"""Every control of the operator screens, driven in a real headless browser against the stand-in camera."""
from __future__ import annotations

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


def test_state_panel_follows_the_camera_and_never_says_no_alerts_when_offline(served: Served, page) -> None:
    page.goto(served.url)
    title, panel = page.locator("#state-title"), page.locator("#state")
    expect(title).to_have_text("No alerts")
    expect(panel).to_have_attribute("data-kind", "ok")
    n = served.add_incident()
    served.show("LIVE", "Critical", n)
    expect(title).to_have_text("Violence")
    expect(panel).to_have_attribute("data-kind", "critical")
    expect(page.locator("#state-sub")).to_contain_text("People 27 and 30, for 7 seconds")
    served.show("LIVE", "Potential", served.add_incident("Violence", "Potential"))
    expect(panel).to_have_attribute("data-kind", "potential")
    for state, text in (("OFFLINE", "Camera offline"), ("FROZEN", "Picture frozen"), ("BLACK", "Picture is black"),
                        ("STARTING", "Starting"), ("ENDED", "Recording ended")):
        served.show(state, "Normal")
        expect(title).to_have_text(text)
        expect(panel).not_to_have_attribute("data-kind", "ok")
    served.show("OFFLINE")
    expect(page.locator("#live")).to_be_hidden()
    assert not page.errors


def test_disconnect_then_reconnect(served: Served, page) -> None:
    page.goto(served.url)
    expect(page.locator("#state-title")).to_have_text("No alerts")
    served.stop()
    expect(page.locator("#state-title")).to_have_text("No connection to UniGuard", timeout=8000)
    expect(page.locator("#link")).to_have_text("Disconnected")
    expect(page.locator("#live")).to_be_hidden()
    served.start()
    expect(page.locator("#state-title")).to_have_text("No alerts", timeout=8000)


def test_confirm_false_alarm_and_acknowledge_key(served: Served, page) -> None:
    n = served.add_incident()
    served.show("LIVE", "Critical", n)
    page.goto(served.url)
    page.locator("#confirm").dblclick()
    expect(page.locator("#confirm")).to_have_text("Confirmed")
    assert served.store.get(n)["review"] == "confirmed"
    expect(page.locator("#false")).to_have_attribute("aria-pressed", "false")
    page.locator("#false").click()
    expect(page.locator("#false")).to_have_text("Marked false")
    assert served.store.get(n)["review"] == "false alarm"
    m = served.add_incident("Distress", "Critical", "fall")
    served.show("LIVE", "Critical", m)
    expect(page.locator("#state-title")).to_have_text("Possible fall")
    page.keyboard.press("a")
    expect(page.locator("#toast")).to_contain_text("Acknowledged")
    assert served.store.get(m)["acknowledged_at"] and not page.errors


def test_a_long_list_of_tracker_ids_is_shortened(served: Served, page) -> None:
    n = served.add_incident("Distress", category="fall", person="30,27,61,64,95")
    served.show("LIVE", "Critical", n)
    page.goto(served.url)
    expect(page.locator("#state-sub")).to_contain_text("Several people")


def test_violence_names_nobody_unless_the_hiding_test_did(served: Served, page) -> None:
    n = served.add_incident(who={"named": [], "score": 0.97, "hidden_score": 0.96, "elsewhere_score": 0.96,
                                 "people_tested": ["27", "30"]})
    served.show("LIVE", "Critical", n)
    page.goto(served.url)
    expect(page.locator("#state-sub")).to_contain_text("Could not tell who")
    expect(page.locator("#why")).to_contain_text("not possible to tell who")
    expect(page.locator("#state")).not_to_contain_text("27")


def test_two_tabs_see_the_same_thing(served: Served, page) -> None:
    other = page.context.new_page()
    n = served.add_incident()
    served.show("LIVE", "Critical", n)
    page.goto(served.url)
    other.goto(served.url)
    page.locator("#confirm").click()
    expect(other.locator("#confirm")).to_have_text("Confirmed")


def test_header_controls_and_layer_toggles_are_remembered(served: Served, page) -> None:
    page.goto(served.url)
    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    page.locator("#theme").click()
    page.locator("#sound").click()
    page.locator("#t-skeleton").click()
    page.locator("#t-blur").click()
    page.locator("#t-boxes").click()
    expect(page.locator("#live")).to_have_attribute("src", re.compile("boxes=0.*skeleton=1.*blur=1"))
    page.reload()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    expect(page.locator("#sound")).to_have_text("Sound on")
    expect(page.locator("#t-skeleton")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#t-boxes")).to_have_attribute("aria-pressed", "false")
    page.keyboard.press("m")
    expect(page.locator("#sound")).to_have_text("Sound off")
    page.locator("#full").click()
    expect(page.locator("html:fullscreen")).to_have_count(1)
    page.keyboard.press("f")
    expect(page.locator("html:fullscreen")).to_have_count(0)
    assert not page.errors


def test_pause_holds_the_picture_and_alerts_still_arrive(served: Served, page) -> None:
    page.goto(served.url)
    expect(page.locator("#live")).not_to_have_js_property("naturalWidth", 0)
    page.locator("#pause").click()
    expect(page.locator("#paused")).to_be_visible()
    expect(page.locator("#live")).to_be_hidden()
    served.show("LIVE", "Critical", served.add_incident())
    expect(page.locator("#state-title")).to_have_text("Violence")
    page.locator("#pause").click()
    expect(page.locator("#live")).to_be_visible()
    assert not page.errors


def test_navigation_filters_and_review_of_an_incident(served: Served, page) -> None:
    served.add_incident("Distress", "Critical", "fall")
    n = served.add_incident()
    page.goto(served.url)
    for name, heading in (("Incidents", "Incidents"), ("System", "System"), ("Review recording", "Review a recording")):
        page.get_by_role("link", name=name, exact=True).click()
        expect(page.get_by_role("heading", name=heading, exact=True)).to_be_attached()
    assert "null" not in page.locator("main").inner_text()
    expect(page.get_by_role("link", name="Performance")).to_have_count(0)
    page.get_by_role("link", name="Incidents").click()
    rows = page.locator(".i-list li")
    expect(rows).to_have_count(2)
    page.locator("#filter").select_option("module:Violence")
    expect(rows).to_have_count(1)
    page.locator("#filter").select_option("review:confirmed")
    expect(page.locator("#screen-incidents")).to_contain_text("No incident matches")
    page.locator("#filter").select_option("level:Critical")
    rows.first.get_by_role("link").click()
    page.get_by_role("button", name="False alarm").dblclick()
    expect(page.get_by_role("button", name="False alarm")).to_have_attribute("aria-pressed", "true")
    assert served.store.get(n)["review"] == "false alarm"
    page.get_by_role("button", name="Confirm").click()
    expect(page.get_by_role("button", name="Confirm")).to_have_attribute("aria-pressed", "true")
    with page.expect_download() as got:
        page.get_by_role("link", name="Export record").click()
    assert got.value.suggested_filename == f"incident-{n}.json"
    page.goto(f"{served.url}/#incident/999")
    expect(page.locator("#screen-incidents")).to_contain_text("There is no incident")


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


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080)])
def test_every_screen_and_button_fits_without_errors(served: Served, browser, theme: str, size: tuple[int, int]) -> None:
    served.add_incident("Distress", "Potential", "Calling for help")
    n = served.add_incident()
    served.show("LIVE", "Critical", n)
    context = browser.new_context(viewport={"width": size[0], "height": size[1]}, accept_downloads=True)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.add_init_script(f"localStorage.setItem('theme', '{theme}')")
    fits = "() => document.documentElement.scrollWidth <= window.innerWidth"
    page.goto(served.url)
    expect(page.locator("#state-title")).to_have_text("Violence")
    for button in ("#pause", "#pause", "#t-boxes", "#t-skeleton", "#t-heat", "#t-zones", "#t-blur", "#sound", "#theme", "#theme", "#confirm"):
        page.locator(button).click()
    assert page.evaluate(fits)
    if size == (1280, 720):    # the whole Live screen, buttons included, without scrolling
        assert page.evaluate("() => document.documentElement.scrollHeight <= window.innerHeight")
    for where in ("incidents", f"incident/{n}", "review", "setup", "system", "live"):
        page.goto(f"{served.url}/#{where}")
        page.wait_for_timeout(300)
        assert page.evaluate(fits), where
    served.show("OFFLINE")
    expect(page.locator("#state-title")).to_have_text("Camera offline")
    assert not errors, errors
    context.close()


@pytest.mark.parametrize("stay", [True, False])
def test_recorded_clips_are_chosen_from_the_menu_or_keys(served: Served, page, stay: bool) -> None:
    chosen: list[tuple[int, bool]] = []
    plain = served.engine.status

    def status() -> dict:
        playing = chosen[-1][0] if chosen else 0
        return dict(plain(), scenes=["Normal", "Violence"], scene_index=playing, scene_credit="someone", stay=stay,
                    added=[], detected=[], scene_s=1.0, zone_drawn=False)

    served.engine.status = status
    served.engine.jump = lambda scene, reset=False: chosen.append((scene, reset))
    page.goto(served.url)
    expect(page.locator("#clip option")).to_have_count(2)
    for only_one_at_a_time in ("#upload", "#draw"):
        expect(page.locator(only_one_at_a_time)).to_be_visible(visible=stay)
    page.locator("#clip").select_option("1")
    expect(page.locator("#clip")).to_have_value("1")
    page.keyboard.press("1")
    expect(page.locator("#clip")).to_have_value("0")
    page.keyboard.press("r")
    expect(page.locator("#clip")).to_have_value("0")
    page.wait_for_timeout(300)
    assert chosen == [(1, False), (0, False), (0, not stay)] and not page.errors


def test_a_distress_alert_states_how_long_the_sign_must_last(served: Served, page) -> None:
    n = served.add_incident("Distress", "Potential", "Calling for help", peak_score=None, threshold=None, person="1",
                            reason="Waving for 7 seconds", settings={"sign_seconds": {"help": 2.0}})
    served.show("LIVE", "Potential", n)
    page.goto(served.url)
    expect(page.locator("#why")).to_contain_text("Waving for 7 seconds. It counts after 2 seconds.")


def test_system_page_shows_what_is_running(served: Served, page) -> None:
    page.goto(served.url + "/#system")
    screen = page.locator("#screen-system")
    expect(screen).to_contain_text("Models loaded")
    expect(screen).to_contain_text("Alert settings")
    expect(screen).not_to_contain_text("is not defined")
    assert not page.errors

from src.web import data


def test_every_function_has_a_status_for_the_screen():
    rows = data.function_status()
    assert len(rows) >= 30 and all(r["name"] and r["status"] for r in rows)


def test_default_model_set_shows_its_own_violence_figure():
    shown = data.performance("demo-mission", {"violence_potential": 0.5, "fall": 0.649966, "suspicious": 0.9653095})
    assert shown["problem"] is None
    violence = next(r for r in shown["in_use"] if r["category"] == "Violence")
    assert violence["n"] == 1600 and "not a test set" in violence["protocol"]


def test_the_new_default_shows_the_video_fall_model_and_when_it_was_chosen():
    th = {"violence_potential": 0.5, "fall": 0.649966, "suspicious": 0.9653095, "fall_video": 0.8404227}
    shown = data.performance("demo-final", th)
    assert shown["problem"] is None
    assert "Video model" in next(r for r in shown["in_use"] if r["category"] == "Falls")["model"]
    falls = [r for r in shown["unseen"] if r["category"] == "Falls"]
    assert len(falls) == 2 and all("after this result was known" in r["set"] for r in falls)

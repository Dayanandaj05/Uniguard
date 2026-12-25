from src.web import data


def test_every_function_has_a_status_for_the_screen():
    rows = data.function_status()
    assert len(rows) >= 30 and all(r["name"] and r["status"] for r in rows)


def test_default_model_set_shows_its_own_violence_figure():
    shown = data.performance("demo-mission", {"violence_potential": 0.5, "fall": 0.649966, "suspicious": 0.9653095})
    assert shown["problem"] is None
    violence = next(r for r in shown["in_use"] if r["category"] == "Violence")
    assert violence["n"] == 1600 and "not a test set" in violence["protocol"]

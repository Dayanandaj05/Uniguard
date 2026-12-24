import json

from src.common.reliability import violence_reliability


def test_sentence_follows_the_measured_band(tmp_path):
    table = tmp_path / "t.json"
    table.write_text(json.dumps({"bands": [{"from": 0.0, "to": 0.5, "windows": 10, "fraction_violent": 0.1},
                                           {"from": 0.5, "to": 0.9, "windows": 4, "fraction_violent": 0.6},
                                           {"from": 0.9, "to": 1.0, "windows": 8, "fraction_violent": 0.97}]}))
    assert violence_reliability(0.95, "demo-new", table).startswith("In validation, 97 in 100")
    assert violence_reliability(0.6, "demo-new", table).startswith("Uncertain.")
    assert violence_reliability(1.0, "demo-new", table).startswith("In validation, 97")
    assert violence_reliability(0.95, "demo", table) is None
    assert violence_reliability(None, "demo-new", table) is None

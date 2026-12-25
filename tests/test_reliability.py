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


def test_the_incident_page_gets_the_sentence_for_a_violence_incident(tmp_path):
    from fastapi.testclient import TestClient

    from src.live.incidents import MODULE_NAMES
    from src.live.store import IncidentStore
    from src.web.server import Operator, create_app
    from src.web.jobs import ReviewJobs

    store = IncidentStore(tmp_path)
    row = store.add(camera="c", module=MODULE_NAMES["violence"], category="violence", level="Critical", started="t",
                    ended="t", stream_start=0.0, stream_end=1.0, peak_score=0.95, threshold=0.946, person="",
                    attribution="", reason="r", evidence={}, model_version="demo-new", status="open")
    jobs = ReviewJobs(tmp_path / "recordings", "configs/demo_new.yaml")
    app = create_app(Operator(None, store, jobs, {"storage": {}}, {}, "demo-new", "x"), allowed_hosts=("testserver",))
    assert "in 100" in TestClient(app).get(f"/api/incidents/{row}").json()["reliability"]

"""The operator interface's API: access rules, review actions, uploads and what "offline" reports."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.web_fake import THRESHOLDS, Served


@pytest.fixture()
def served(tmp_path: Path) -> Served:
    return Served(tmp_path)


def client(served: Served) -> TestClient:
    return TestClient(served.app, base_url="http://127.0.0.1:8700", raise_server_exceptions=False)


def test_other_hosts_and_other_pages_are_refused(served: Served) -> None:
    c = client(served)
    assert c.get("/api/incidents").status_code == 200
    assert c.get("/api/incidents", headers={"host": "evil.example"}).status_code == 403
    assert c.post("/api/incidents/1/acknowledge", headers={"origin": "http://evil.example"}).status_code == 403


def test_review_actions_are_saved(served: Served) -> None:
    c, n = client(served), served.add_incident()
    assert c.post(f"/api/incidents/{n}/acknowledge").json()["acknowledged_at"]
    assert c.post(f"/api/incidents/{n}/review", json={"verdict": "false alarm"}).json()["review"] == "false alarm"
    assert c.post(f"/api/incidents/{n}/review", json={"verdict": "maybe"}).status_code == 422
    assert c.post("/api/incidents/999/acknowledge").status_code == 404
    assert c.get("/api/incidents", params={"review": "unreviewed"}).json() == []


def test_evidence_names_cannot_leave_the_folder(served: Served) -> None:
    c, n = client(served), served.add_incident(evidence={"clip": "../../../../etc/hosts"})
    assert c.get(f"/api/incidents/{n}/file/clip").status_code == 404
    assert c.get(f"/api/incidents/{n}/file/incidents.db").status_code == 404


def test_offline_camera_has_no_level_and_no_picture(served: Served) -> None:
    served.show("OFFLINE")
    assert served.operator.snapshot()["status"]["level"] is None
    assert served.operator.frame(False, False, False) is None


def test_uploads_are_refused_while_a_camera_is_watched(served: Served) -> None:
    r = client(served).post("/api/recordings", files={"file": ("a.mp4", b"x" * 200)})
    assert r.status_code == 409 and "camera" in r.json()["detail"]


def test_upload_progress_result_and_bad_files(tmp_path: Path) -> None:
    served = Served(tmp_path, camera=False)
    served.jobs.step_s = 0.05
    c = client(served)
    assert c.post("/api/recordings", files={"file": ("a.txt", b"x" * 200)}).status_code == 409
    assert c.post("/api/recordings", files={"file": ("a.mp4", b"")}).status_code == 409
    job = c.post("/api/recordings", files={"file": ("../../a.mp4", b"x" * 200)}).json()
    assert job["name"] == "a.mp4"
    done = wait(c, job["id"])
    assert done["state"] == "done" and done["result"]["moments"][0]["module"] == "Violence"
    bad = c.post("/api/recordings", files={"file": ("broken.mp4", b"x")}).json()
    assert wait(c, bad["id"])["error"] == "this file is not a video"


def test_cancel_and_one_job_at_a_time(tmp_path: Path) -> None:
    served = Served(tmp_path, camera=False)
    served.jobs.step_s = 5
    c = client(served)
    job = c.post("/api/recordings", files={"file": ("a.mp4", b"x" * 200)}).json()
    assert c.post("/api/recordings", files={"file": ("b.mp4", b"x" * 200)}).status_code == 409
    assert c.post(f"/api/recordings/{job['id']}/cancel").json()["state"] == "cancelled"
    time.sleep(0.3)
    assert c.get(f"/api/recordings/{job['id']}").json()["state"] == "cancelled"
    assert c.post(f"/api/recordings/{job['id']}/cancel").status_code == 409
    served.jobs.clean(now=time.time() + 15 * 86400)
    assert not (tmp_path / "recordings" / job["id"]).exists()


def test_performance_shows_only_figures_for_the_live_thresholds(served: Served) -> None:
    p = client(served).get("/api/performance").json()
    assert p["problem"] is None and {r["category"] for r in p["in_use"]} == {"Violence", "Falls"}  # suspicious activity is off
    served.operator.thresholds = THRESHOLDS | {"fall": 0.5}
    p = client(served).get("/api/performance").json()
    assert "Falls" in p["problem"] and "Falls" not in {r["category"] for r in p["in_use"]}


def wait(c: TestClient, job_id: str) -> dict:
    for _ in range(200):
        got = c.get(f"/api/recordings/{job_id}").json()
        if got["state"] != "running":
            return got
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def test_camera_rules_are_checked_saved_and_applied(served: Served) -> None:
    c = client(served)
    assert c.get("/api/camera/rules").json()["zones"] == []
    good = {"zones": [{"name": "door", "polygon": [[0, 0], [0.5, 0], [0.5, 1]], "entry": True}], "left_object_s": 30}
    assert c.put("/api/camera/rules", json=good).json()["left_object_s"] == 30
    assert served.engine.rules.rules.zones[0].name == "door"
    assert c.get("/api/camera/rules").json()["zones"][0]["entry"] is True
    for bad in ({"zones": [{"name": "x", "polygon": [[0, 0]]}]}, {"zones": [{"nonsense": 1}]}, [1, 2]):
        assert c.put("/api/camera/rules", json=bad).status_code == 422 and served.engine.rules.rules.zones
    assert c.put("/api/camera/rules", json=good, headers={"origin": "http://evil.example"}).status_code == 403
    assert c.get("/api/camera/frame.jpg").headers["content-type"] == "image/jpeg"


def test_body_points_behind_a_sign_are_drawn_on_the_picture() -> None:
    import numpy as np

    from src.web import overlay

    frame = np.zeros((480, 640, 3), np.uint8)
    keypoints = np.zeros((17, 3))
    keypoints[[9, 10]] = [[200, 200, 0.9], [400, 200, 0.9]]
    people = {"1": ([100.0, 100.0, 500.0, 400.0], keypoints)}
    drawn = overlay.draw(frame, people, {}, boxes=False, marks={"1": [9, 10]})
    assert tuple(drawn[200, 200]) == overlay.MARK and tuple(drawn[200, 400]) == overlay.MARK
    assert not overlay.draw(frame, people, {}, boxes=False).any()


def test_history_cannot_be_altered_and_keeps_every_change(tmp_path) -> None:
    import sqlite3

    import pytest

    from src.live.store import IncidentStore

    store = IncidentStore(tmp_path)
    one = store.add(camera="c", level="Potential", status="open")
    store.update(one, level="Critical")
    store.review(one, "confirmed", "  A Guard  ")
    assert store.get(one)["reviewer"] == "A Guard"
    changes = [c["changes"] for c in store.history(one)]
    assert changes[0]["level"] == "Potential" and changes[1] == {"level": "Critical"} and changes[-1]["review"] == "confirmed"
    for statement in ("UPDATE history SET changes = '{}'", "DELETE FROM history"):
        with pytest.raises(sqlite3.DatabaseError), store.db:
            store.db.execute(statement)
    store.clear()
    assert store.history(one)  # a demo reset forgets incidents, not what happened

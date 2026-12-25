import json

from src.live.learning import candidate, write_report
from src.live.store import IncidentStore


def _rows(real, false):
    return [{"module": "Violence", "peak_score": s, "review": v}
            for v, scores in (("confirmed", real), ("false alarm", false)) for s in scores]


def test_candidate_keeps_every_confirmed_alert():
    row = candidate(_rows([0.95, 0.96, 0.97, 0.98, 0.99], [0.90, 0.91, 0.94, 0.96, 0.97]))["Violence"]
    assert row["threshold"] == 0.95 and row["removed"] == 3


def test_too_few_reviews_change_nothing():
    row = candidate(_rows([0.95], [0.90]))["Violence"]
    assert row["threshold"] is None and "needs" in row["note"]


def test_export_copies_evidence_and_applies_nothing(tmp_path):
    store = IncidentStore(tmp_path / "live")
    ident = store.add(module="Violence", level="Critical", peak_score=0.97)
    store.evidence_folder(ident).mkdir(parents=True)
    (store.evidence_folder(ident) / "clip.mp4").write_bytes(b"x")
    store.review(ident, "false alarm")
    store.add(module="Violence", level="Critical", peak_score=0.99)  # not reviewed
    report = write_report(store, tmp_path / "out")
    store.close()
    assert report["reviewed"] == 1 and report["applied"] is False
    assert (tmp_path / "out/false_alarm" / f"incident_{ident}" / "clip.mp4").is_file()
    assert json.loads((tmp_path / "out/candidate.json").read_text())["reviewed"] == 1

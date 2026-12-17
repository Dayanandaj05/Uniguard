from __future__ import annotations

from scripts.cauca_keypoints import describe


def test_label_and_subject_come_from_folders() -> None:
    assert describe("CAUCAFall/Subject.3/Fall backwards/a.avi") == {
        "subject": "Subject.3", "activity": "Fall backwards", "label": 1}
    assert describe("CAUCAFall/Subject.10/Sit down/b.avi")["label"] == 0

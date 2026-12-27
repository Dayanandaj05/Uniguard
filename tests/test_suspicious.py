"""The suspicious-activity module in the pipeline and its per-person heatmaps."""

from __future__ import annotations

import numpy as np
import torch

from src.actions.evidence import _in_frame
from src.app.pipeline import analyse
from src.experts.suspicious import SuspiciousExpert
from src.models.person_crime import PersonCrime


def test_each_person_over_threshold_gets_an_alert() -> None:
    tracked = {"fps": 30.0, "num_frames": 150, "track_ids": ["1", "2"],
               "tracks": [np.zeros((150, 17, 3))] * 2, "boxes": [[[0, 0, 10, 20]] * 150] * 2}

    class Fake:
        threshold = 0.5

        def __call__(self, s, e):
            return {"1": {"class": "Robbery", "p": 0.9}, "2": {"class": "Assault", "p": 0.1}}

    res = analyse(tracked, suspicious=Fake())
    assert [(a["module"], a["category"], a["track_id"]) for a in res["alerts"]] == [("Suspicious activity", "Robbery", "1")]
    assert res["windows"][0]["level"] == "Potential"


def test_expert_scores_and_explains_one_person(tmp_path) -> None:
    import cv2

    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(40):
        w.write(np.zeros((64, 64, 3), np.uint8))
    w.release()
    weights = tmp_path / "p.pt"
    classes = ["Normal", "Assault", "Burglary", "Fighting", "Robbery", "Shoplifting"]
    torch.save({"state": PersonCrime().state_dict(), "classes": classes, "threshold": 0.5}, weights)
    backbone = torch.nn.Conv2d(3, 1280, 32, 32)
    tracked = {"fps": 10.0, "num_frames": 40, "track_ids": ["3"], "boxes": [[[8, 8, 40, 56]] * 40]}
    out = SuspiciousExpert(video, tracked, weights, backbone)(0, 40)
    # violent classes are shown as "Unusual behaviour"; the random weights can pick any
    assert out["3"]["class"] in (*classes[1:], "Unusual behaviour") and 0 <= out["3"]["p"] <= 1
    picks, cams = _in_frame(out["3"], (64, 64))
    assert cams.shape == (16, 64, 64) and len(picks) == 16

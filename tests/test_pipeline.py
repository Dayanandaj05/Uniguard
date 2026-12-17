"""Pipeline and renderer tests on synthetic tracks and video."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.app.pipeline import analyse
from src.fusion.alerts import load_alerts_config
from src.xai.render import render


CFG = replace(load_alerts_config(), t1_potential=0.45, t2_critical=0.75)  # independent of the tuned values


def _tracked(fall: bool, n: int = 300) -> dict:
    k = np.zeros((n, 17, 3))
    for t in range(n):
        down = fall and t >= 200
        k[t, [11, 12]] = (20.0, 50.0 if down else 30.0, 1.0)
        k[t, [5, 6]] = (50.0, 50.0, 1.0) if down else (20.0, 10.0, 1.0)
    return {"fps": 30.0, "num_frames": n, "track_ids": ["1"], "tracks": [k], "boxes": [[[5, 5, 55, 55]] * n]}


def test_still_person_raises_no_alert_and_missing_scorer_is_null() -> None:
    res = analyse(_tracked(False))
    assert not res["alerts"] and res["violence_scorer"] is False
    assert all(w["level"] == "Normal" and w["violence_score"] is None for w in res["windows"])


def test_fall_is_critical_once_and_names_the_track() -> None:
    res = analyse(_tracked(True))
    assert [a["level"] for a in res["alerts"]] == ["Critical"]
    assert res["alerts"][0]["track_id"] == "1" and res["alerts"][0]["category"] == "fall"


def test_violence_needs_two_windows() -> None:
    res = analyse(_tracked(False), violence=lambda i: (0.6 if i else 0.0, None), alert_cfg=CFG)
    assert [w["level"] for w in res["windows"]] == ["Normal", "Normal", "Potential"]


def test_single_window_video_can_alert_on_violence() -> None:
    res = analyse(_tracked(False, 150), violence=lambda i: (0.9, None), alert_cfg=CFG)
    assert [w["level"] for w in res["windows"]] == ["Critical"] and len(res["alerts"]) == 1


def test_render_writes_all_frames(tmp_path: Path) -> None:
    src = tmp_path / "in.mp4"
    out = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    for _ in range(20):
        out.write(np.zeros((64, 64, 3), np.uint8))
    out.release()
    tracked = _tracked(False, 20)
    path = render(src, tracked, analyse(tracked), tmp_path / "out.mp4")
    assert int(cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FRAME_COUNT)) == 20

"""Synthetic-data tests for `scripts/prepare_distress_clips.py`."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scripts.prepare_distress_clips import crop_right_half, plan_clips


def test_split_is_by_person_and_labels_follow_folders(tmp_path: Path) -> None:
    for s in (1, 2, 3, 4):
        for kind in ("ADL", "Fall"):
            d = tmp_path / "gmdcsa24" / "x" / "repo" / f"Subject {s}" / kind
            d.mkdir(parents=True)
            (d / "01.mp4").touch()
    (tmp_path / "urfd").mkdir()
    (tmp_path / "urfd" / "fall-01-cam0.mp4").touch()
    (tmp_path / "urfd" / "adl-01-cam0.mp4").touch()
    rows = plan_clips(tmp_path)
    assert len(rows) == 10 and len({r["clip"] for r in rows}) == 10
    assert {r["subject"] for r in rows if r["split"] == "test"} == {"1", "4"}
    assert {r["subject"] for r in rows if r["split"] == "tuning"} == {"2", "3", "unknown"}
    assert all((r["label"] == 1) == (r["category"] == "fall") for r in rows)


def test_crop_keeps_right_half(tmp_path: Path) -> None:
    src, dst = tmp_path / "a.mp4", tmp_path / "b.mp4"
    out = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (128, 64))
    frame = np.zeros((64, 128, 3), np.uint8)
    frame[:, 64:] = 255
    for _ in range(5):
        out.write(frame)
    out.release()
    crop_right_half(src, dst)
    ok, got = cv2.VideoCapture(str(dst)).read()
    assert ok and got.shape == (64, 64, 3) and got.mean() > 240

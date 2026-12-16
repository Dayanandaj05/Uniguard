"""Front-end tests with a fake detector and tracker on a synthetic video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.run_frontend import select_clips
from src.frontend.tracks import track_video


class _Track:
    def __init__(self, tid: int, box: list[float], extra: np.ndarray, confirmed: bool) -> None:
        self.track_id, self.time_since_update, self._box = tid, 0, box
        self._extra, self._confirmed = extra, confirmed

    def get_det_supplementary(self) -> np.ndarray:
        return self._extra

    def to_ltrb(self, orig: bool = False) -> list[float]:
        return self._box

    def is_confirmed(self) -> bool:
        return self._confirmed


class _Tracker:
    """Track 1 is seen in every frame with a detection; track 2 is never confirmed."""

    def update_tracks(self, dets, frame, others):
        if not dets:
            return []
        return [_Track(1, [0, 0, 1, 1], others[0], True), _Track(2, [0, 0, 1, 1], others[0], False)]


def _video(path: Path, n: int) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(n):
        out.write(np.zeros((64, 64, 3), np.uint8))
    out.release()


def test_missed_frames_stay_zero_and_unconfirmed_tracks_drop(tmp_path: Path) -> None:
    _video(tmp_path / "v.mp4", 4)
    calls = iter(range(4))

    def detector(frame: np.ndarray):
        return [] if next(calls) == 2 else [([0.0, 0.0, 1.0, 1.0], 0.9, np.ones((17, 3)))]

    res = track_video(tmp_path / "v.mp4", detector, _Tracker())
    assert res["track_ids"] == ["1"] and res["num_frames"] == 4
    assert res["tracks"][0].shape == (4, 17, 3)
    assert res["tracks"][0][2].sum() == 0 and res["boxes"][0][2] is None
    assert res["tracks"][0][3].sum() == 51


def test_test_split_needs_freeze_flag(tmp_path: Path) -> None:
    manifest = tmp_path / "m.csv"
    manifest.write_text("clip,split\na.mp4,tuning\nb.mp4,test\n")
    assert [r["clip"] for r in select_clips(manifest, "tuning", False)] == ["a.mp4"]
    with pytest.raises(SystemExit):
        select_clips(manifest, "test", False)

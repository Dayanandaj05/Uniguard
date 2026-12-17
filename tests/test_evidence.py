"""Evidence clip and crop on a synthetic video."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.actions.evidence import save_evidence


def test_clip_and_crop_are_written(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for _ in range(30):
        w.write(np.zeros((64, 64, 3), np.uint8))
    w.release()
    tracked = {"track_ids": ["1"], "boxes": [[[5, 5, 30, 40]] * 30]}
    result = {"fps": 10.0, "windows": [{"start_frame": 0, "end_frame": 30, "track_id": "1"}],
              "alerts": [{"timestamp": "video+3.00s", "level": "Critical", "track_id": "1"}]}
    save_evidence(video, tracked, result, tmp_path / "e")
    alert = result["alerts"][0]
    assert Path(alert["clip_path"]).is_file() and cv2.imread(alert["crop_path"]).shape[:2] == (35, 25)

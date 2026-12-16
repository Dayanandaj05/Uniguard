"""False-alarm summary on synthetic tracks."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.false_alarms import summarise


def test_alerts_per_hour(tmp_path: Path) -> None:
    n = 30 * 3600 // 10  # six minutes
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"fps": 30.0, "num_frames": n, "track_ids": [], "tracks": [], "boxes": [],
                             "violence": [0.9] * 200}))
    out = summarise([f])
    assert abs(out["hours"] - 0.1) < 1e-9
    assert out["alerts"] == {"full": 1, "fall_only": 0, "violence_only": 1}
    assert out["alerts_per_hour"]["violence_only"] == 10.0
    assert out["fraction_of_windows_with_a_person"] == 0

"""One regression test per open bug in outputs/verify/VERIFY.md section 3."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.app.pipeline import analyse
from src.common.paths import redact_paths
from src.fusion.alerts import load_alerts_config
from src.xai.render import view_at

ROOT = Path(__file__).resolve().parents[1]
CFG = replace(load_alerts_config(), t1_potential=0.45, t2_critical=0.75)


def _tracked(n: int = 600, fall_at: int | None = None, ids: tuple[str, ...] = ("1",)) -> dict:
    """One upright person per id; the first one goes down at `fall_at`."""
    tracks, boxes = [], []
    for j, _ in enumerate(ids):
        k = np.zeros((n, 17, 3))
        for t in range(n):
            down = j == 0 and fall_at is not None and t >= fall_at
            k[t, [11, 12]] = (20.0, 50.0 if down else 30.0, 1.0)
            k[t, [5, 6]] = (50.0, 50.0, 1.0) if down else (20.0, 10.0, 1.0)
        tracks.append(k)
        boxes.append([[5, 5, 55, 55]] * n)
    return {"fps": 30.0, "num_frames": n, "track_ids": list(ids), "tracks": tracks, "boxes": boxes}


def test_fall_during_critical_violence_raises_its_own_distress_alert() -> None:
    res = analyse(_tracked(fall_at=400), violence=lambda i: (0.9, None), alert_cfg=CFG)
    assert [(a["module"], a["level"]) for a in res["alerts"]] == [("Violence", "Critical"), ("Distress", "Critical")]


def test_lying_after_a_fall_is_the_same_event_even_with_a_new_id() -> None:
    tracked = _tracked(600, fall_at=400)
    tracked["track_ids"] = ["1", "2"]  # the tracker loses ID 1 as the person lands and calls them ID 2
    before, after = tracked["tracks"][0].copy(), tracked["tracks"][0].copy()
    before[440:], after[:440] = 0.0, 0.0
    tracked["tracks"] = [before, after]
    tracked["boxes"] = [[[5, 5, 55, 55]] * 440 + [None] * 160, [None] * 440 + [[5, 5, 55, 55]] * 160]
    assert [a["cue"] for a in analyse(tracked)["alerts"]] == ["fall"]


class _Suspicious:
    """A detector whose person gets a new tracker ID in every window."""
    threshold = 0.5

    def __init__(self, active: set[int] | None = None) -> None:
        self.calls, self.active = 0, active

    def __call__(self, start: int, end: int) -> dict:
        self.calls += 1
        if self.active is not None and self.calls not in self.active:
            return {}
        return {str(self.calls): {"class": "Robbery", "p": 0.9}}


def test_suspicious_is_one_incident_across_tracker_ids() -> None:
    res = analyse(_tracked(1800), suspicious=_Suspicious())
    assert [a["module"] for a in res["alerts"]] == ["Suspicious activity"]


def test_suspicious_alerts_again_after_a_quiet_gap_longer_than_the_cooldown() -> None:
    res = analyse(_tracked(1800), suspicious=_Suspicious(active={1, 2, 20}))  # windows are 2.5 s apart
    assert len(res["alerts"]) == 2


def test_banner_is_not_red_before_the_fall_happens() -> None:
    res = analyse(_tracked(150, fall_at=90))
    assert res["alerts"][0]["event_s"] == 3.0
    assert view_at(res["windows"], 30)["level"] == "Normal"
    assert view_at(res["windows"], 89)["level"] == "Normal"
    assert view_at(res["windows"], 90)["level"] == "Critical"


def test_fall_late_in_a_window_still_turns_the_banner_red() -> None:
    res = analyse(_tracked(600, fall_at=200))  # after the next window has already started
    assert all(view_at(res["windows"], i)["level"] == "Normal" for i in range(200))
    assert view_at(res["windows"], 200)["level"] == "Critical"


def _app(folder: Path):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "app" / "dashboard.py"), default_timeout=60)
    app.session_state["run"] = str(folder)
    app.session_state["source"] = ("None", None)  # otherwise the app forgets the run as stale
    return app.run()


def test_deleted_video_in_an_old_run_gives_a_message_not_a_traceback(tmp_path: Path) -> None:
    window = {"start_frame": 0, "end_frame": 150, "level": "Normal", "why": "x", "violence_score": 0.1,
              "fall_score": 0.0}
    (tmp_path / "alerts.json").write_text(json.dumps({"fps": 30.0, "windows": [window], "alerts": []}))
    app = _app(tmp_path)
    assert not app.exception
    assert any("video of this run has been deleted" in w.value for w in app.warning)


def test_deleted_run_folder_gives_a_message_not_a_traceback(tmp_path: Path) -> None:
    app = _app(tmp_path / "gone")
    assert not app.exception
    assert any("no longer on this computer" in w.value for w in app.warning)


def test_redact_paths_keeps_names_and_drops_folders() -> None:
    text = f"no frames decoded: {ROOT}/outputs/app/1/input.mp4; also '/Users/someone/My Films/a.mp4' and /tmp/x/y.pt"
    out = redact_paths(text)
    assert "/Users" not in out and str(ROOT) not in out and "/tmp" not in out
    assert "outputs/app/1/input.mp4" in out and "a.mp4" in out and "y.pt" in out
    assert redact_paths("video+7.50s 3/4 and/or configs/demo.yaml") == "video+7.50s 3/4 and/or configs/demo.yaml"


def test_unreadable_video_error_shows_no_full_path(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    done = subprocess.run([sys.executable, "scripts/run_pipeline.py", str(bad), "--out", str(tmp_path / "o")],
                          capture_output=True, text=True, cwd=ROOT)
    assert "error: cannot read this video" in done.stderr
    message = done.stderr[done.stderr.index("error: cannot read"):]
    log = json.loads((tmp_path / "o" / "run_log.json").read_text())
    assert str(tmp_path) not in message and str(tmp_path) not in log["error"]

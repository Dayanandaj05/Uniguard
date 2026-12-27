"""The locked-set script: counting on made-up clips, and its refusal to run without a committed plan."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts import distress_final as final
from tests.test_signs import body, lying


def write(path: Path, person, seconds: float, motion: float = 0.3) -> Path:
    fps, n = 10.0, int(seconds * 10)
    got = [person(i / fps) for i in range(n)]
    np.savez(path, fps=np.float32(fps), size=np.array([640, 480]), boxes=np.array([[g[0] for g in got]], np.float32),
             tracks=np.array([[g[1] for g in got]], np.float32), motion=np.full((1, n), motion, np.float32))
    return path


def test_clips_are_counted_by_sign_and_level(tmp_path: Path) -> None:
    down = final.fired(write(tmp_path / "1.npz", lambda t: lying(), 15, motion=0.0))
    assert down["fired"]["down"] == {"watch": True, "alert": True} and not down["fired"]["help"]["watch"]
    assert len(down["events"]) == 1 and down["events"][0]["signs"] == ["down"]
    calm = final.fired(write(tmp_path / "2.npz", lambda t: body(), 15))
    assert not calm["events"]
    got = final.share([down, calm], "down")
    assert got["fired"] == 1 and got["share"] == 0.5 and got["ci95"][0] < 0.5 < got["ci95"][1]


def test_it_refuses_to_run_without_a_committed_plan() -> None:
    if (final.ROOT / final.PLAN).exists() or final.OUT.exists():
        return  # after the freeze the other refusals apply
    run = subprocess.run([sys.executable, "scripts/distress_final.py"], cwd=final.ROOT, capture_output=True, text=True)
    assert run.returncode != 0 and "not committed" in run.stderr

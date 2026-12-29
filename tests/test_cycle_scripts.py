"""pause.sh and resume.sh suspend and continue only the jobs the build started."""
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def state(pid: int) -> str:
    return subprocess.run(["ps", "-o", "state=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def test_pause_and_resume(tmp_path: Path) -> None:
    env = {**os.environ, "UNIGUARD_JOBS": str(tmp_path / "jobs"), "UNIGUARD_PAUSE": str(tmp_path / "PAUSE")}
    run = lambda *a: subprocess.run(a, cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    out = run("scripts/jobs.sh", "start", "test_sleep", "sleep", "30")
    pid = int(out.split("process ")[1].split(",")[0])
    other = subprocess.Popen(["sleep", "30"])
    try:
        run("./pause.sh")
        time.sleep(0.2)
        assert (tmp_path / "PAUSE").exists()
        assert state(pid).startswith("T")
        assert not state(other.pid).startswith("T")
        run("scripts/jobs.sh", "continue")
        time.sleep(0.2)
        assert not state(pid).startswith("T")
    finally:
        other.kill()
        subprocess.run(["kill", "-CONT", str(pid)], capture_output=True)
        subprocess.run(["kill", str(pid)], capture_output=True)
        (ROOT / "cache/cycles/test_sleep.log").unlink(missing_ok=True)

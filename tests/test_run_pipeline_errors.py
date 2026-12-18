import subprocess
import sys


def test_unreadable_video_gives_a_plain_message_not_a_traceback(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    done = subprocess.run([sys.executable, "scripts/run_pipeline.py", str(bad), "--out", str(tmp_path / "o")],
                          capture_output=True, text=True)
    assert done.returncode != 0
    assert "error: cannot read this video" in done.stderr
    assert "Traceback" not in done.stderr

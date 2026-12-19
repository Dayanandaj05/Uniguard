from pathlib import Path

from src.app.dashboard import pipeline_command


def test_high_accuracy_flag_only_when_chosen():
    base = pipeline_command(Path("v.mp4"), Path("out"), "strict", False)
    assert "--high-accuracy" not in base and base[-2:] == ["--preset", "strict"]
    assert pipeline_command(Path("v.mp4"), Path("out"), "standard", True)[-1] == "--high-accuracy"

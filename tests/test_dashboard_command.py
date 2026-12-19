from pathlib import Path

from src.app.dashboard import pipeline_command


def test_high_accuracy_flag_only_when_chosen():
    base = pipeline_command(Path("v.mp4"), Path("out"), "strict", False)
    assert "--high-accuracy" not in base and base[-2:] == ["--preset", "strict"]
    assert pipeline_command(Path("v.mp4"), Path("out"), "standard", True)[-1] == "--high-accuracy"


def test_optional_modes_map_to_flags():
    cmd = pipeline_command(Path("v.mp4"), Path("out"), "standard", False, clip_ensemble=True, accurate_falls=True)
    assert cmd[-3:] == ["--violence-model", "ensemble", "--accurate-falls"]
    # VideoMAE and the CLIP ensemble are alternatives: high accuracy wins
    assert "--violence-model" not in pipeline_command(Path("v.mp4"), Path("out"), "standard", True, clip_ensemble=True)

from pathlib import Path

from src.app.dashboard import pipeline_command


def test_high_accuracy_flag_only_when_chosen():
    base = pipeline_command(Path("v.mp4"), Path("out"), "strict", False)
    assert "--high-accuracy" not in base and base[-2:] == ["--preset", "strict"]
    assert pipeline_command(Path("v.mp4"), Path("out"), "standard", True)[-1] == "--high-accuracy"


def test_optional_modes_map_to_flags():
    cmd = pipeline_command(Path("v.mp4"), Path("out"), "standard", False, violence_model="vit", accurate_falls=True)
    assert cmd[-3:] == ["--violence-model", "vit", "--accurate-falls"]
    # VideoMAE and the fine-tuned ViT are alternatives: high accuracy wins
    assert "--violence-model" not in pipeline_command(Path("v.mp4"), Path("out"), "standard", True, violence_model="vit")

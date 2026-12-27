import numpy as np

from src.app.pipeline import WindowDecider
from src.experts.fall_videomae import people_box, prepare
from src.fusion.alerts import AlertConfig

CFG = AlertConfig(t1_potential=0.5, t2_critical=0.9, release_threshold=0.3, persistence_windows=1, cooldown_seconds=30)
EMPTY = {"fps": 10.0, "num_frames": 50, "track_ids": [], "tracks": [], "boxes": []}


def test_video_model_can_report_a_fall_with_nobody_tracked():
    window, _ = WindowDecider(alert_cfg=CFG).step(0, EMPTY, 0, 50, 5.0, 0.0, fall_video=(0.95, 0.84))
    assert window["category"] == "fall" and window["track_id"] == "?" and window["fall_score"] == 0.95
    calm, _ = WindowDecider(alert_cfg=CFG).step(0, EMPTY, 0, 50, 5.0, 0.0, fall_video=(0.5, 0.84))
    assert calm["fall_score"] == 0.0 and calm["category"] is None


def test_crop_and_input_shapes():
    assert people_box(np.zeros((0, 4)), 240, 320) is None
    assert people_box(np.array([[100.0, 100, 140, 180]]), 240, 320) == (56, 76, 184, 204)
    assert prepare([np.zeros((480, 640, 3), np.uint8)] * 16).shape == (16, 3, 224, 224)


def test_a_score_under_the_threshold_is_uncertain_and_silent():
    window, _ = WindowDecider(alert_cfg=CFG).step(0, EMPTY, 0, 50, 5.0, 0.0, fall_video=(0.6, 0.84))
    assert window["modules"]["distress"]["level"] == "Watch" and window["level"] == "Normal"
    assert "uncertain" in window["modules"]["distress"]["reason"]


def test_file_analysis_lets_the_video_model_decide():
    from src.app.pipeline import analyse

    tracked = dict(EMPTY, num_frames=150)
    seen = []

    def fall_video(start, end):
        seen.append((start, end))
        return (0.95 if start == 0 else 0.1), 0.84

    result = analyse(tracked, alert_cfg=CFG, fall_video=fall_video)
    assert seen == [(w["start_frame"], w["end_frame"]) for w in result["windows"]] and len(seen) == 5
    assert [a["category"] for a in result["alerts"]] == ["fall"]
    assert not analyse(tracked, alert_cfg=CFG)["alerts"]


def test_default_set_and_switch_differ_only_in_the_fall_model():
    import yaml

    from scripts.live import FALL_MODELS
    from src.live.config import load_live_config

    new, old = (yaml.safe_load(open(FALL_MODELS[k])) for k in ("video", "keypoints"))
    assert load_live_config(None)["models"] == FALL_MODELS["video"]
    assert {k for k in new["thresholds"] if new["thresholds"][k] != old["thresholds"].get(k)} == {"fall_video"}
    assert {k: v for k, v in new.items() if k not in ("name", "weights", "sha256", "thresholds")} == {
        k: v for k, v in old.items() if k not in ("name", "weights", "sha256", "thresholds")}  # theft stays off in both
    assert {k: v for k, v in new["sha256"].items() if not k.startswith("fall_video")} == old["sha256"]


def test_presets_move_the_threshold_of_the_model_that_decides():
    from types import SimpleNamespace

    from src.live import presets

    cfg = AlertConfig(t1_potential=0.5, t2_critical=0.999, release_threshold=0.3, persistence_windows=2, cooldown_seconds=30)
    models = SimpleNamespace(thresholds={"violence_potential": 0.5, "violence_critical": 0.999, "fall": 0.65,
                                         "suspicious": 0.965, "fall_video": 0.84},
                             suspicious=SimpleNamespace(threshold=0.965), fall_model={"threshold": 0.65}, alert_cfg=cfg)
    decider = WindowDecider(alert_cfg=cfg, fall_model=models.fall_model)
    presets.apply(models, decider, "quiet")
    assert models.thresholds["fall_video"] == 0.95 and models.fall_model["threshold"] == 0.65
    presets.apply(models, decider, "balanced")
    assert models.thresholds["fall_video"] == 0.84

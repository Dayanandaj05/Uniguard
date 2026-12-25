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

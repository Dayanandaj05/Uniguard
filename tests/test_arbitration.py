"""Arbitration rules on synthetic alerts (tmp-free: pure functions)."""
import json

from src.fusion.arbitration import ArbitrationConfig, arbitrate, load_config, people_in_window

FPS = 10.0


def tracked(*spans: tuple[int, int]) -> dict:
    """One track per (first, last) frame span, 100 frames at 10 fps."""
    boxes = [[[0, 0, 5, 5] if a <= i <= b else None for i in range(100)] for a, b in spans]
    return {"fps": FPS, "num_frames": 100, "boxes": boxes, "track_ids": [str(i) for i in range(len(spans))]}


WINDOWS = [{"start_frame": 0, "end_frame": 50}, {"start_frame": 25, "end_frame": 75}, {"start_frame": 50, "end_frame": 100}]


def alert(module: str, level: str, t: float, ids: str | None, **scores: float) -> dict:
    return {"module": module, "level": level, "category": "fall" if module == "Distress" else module.lower(),
            "track_id": ids, "timestamp": f"video+{t:.2f}s", "expert_scores": scores}


def test_fall_precedence_drops_potential_violence_for_the_faller_only():
    fall = alert("Distress", "Critical", 7.5, "8", fall=0.9)
    near = alert("Violence", "Potential", 10.0, "8,9", violence=0.96)
    other = alert("Violence", "Potential", 10.0, "3,4", violence=0.96)
    late = alert("Violence", "Potential", 20.0, "8,9", violence=0.96)
    kept = arbitrate([fall, near, other, late], WINDOWS, tracked((0, 99), (0, 99)), ArbitrationConfig(True), 0.994)
    assert kept == [fall, other, late]


def test_fall_precedence_never_drops_critical_or_strong_violence_or_the_fall():
    fall = alert("Distress", "Critical", 7.5, "8", fall=0.9)
    strong = alert("Violence", "Potential", 8.0, "8,9", violence=0.999)
    critical = alert("Violence", "Critical", 8.0, "8,9", violence=0.999)
    kept = arbitrate([fall, strong, critical], WINDOWS, tracked((0, 99)), ArbitrationConfig(True), 0.994)
    assert kept == [fall, strong, critical]


def test_fall_precedence_drops_suspicious_alert_of_the_faller():
    fall = alert("Distress", "Critical", 7.5, "8", fall=0.9)
    sus = alert("Suspicious activity", "Potential", 7.5, "8", suspicious=0.98)
    assert arbitrate([fall, sus], WINDOWS, tracked((0, 99)), ArbitrationConfig(True), 0.994) == [fall]


def test_two_person_gate_needs_two_tracks_in_the_window():
    v = alert("Violence", "Potential", 5.0, "1", violence=0.9)
    cfg = ArbitrationConfig(two_person_gate=True)
    assert arbitrate([v], WINDOWS, tracked((0, 99)), cfg, 0.994) == []
    assert arbitrate([v], WINDOWS, tracked((0, 99), (0, 99)), cfg, 0.994) == [v]
    assert arbitrate([v], WINDOWS, tracked((0, 99), (0, 3)), cfg, 0.994) == []  # second person barely seen


def test_everything_off_changes_nothing():
    alerts = [alert("Distress", "Critical", 7.5, "8", fall=0.9), alert("Violence", "Potential", 8.0, "8", violence=0.9)]
    assert arbitrate(alerts, WINDOWS, tracked((0, 99)), ArbitrationConfig(), 0.994) == alerts


def test_people_in_window_counts_tracks_seen_a_third_of_the_time():
    t = tracked((0, 99), (0, 10), (0, 40))
    assert people_in_window(t, 0, 50) == 2


def test_config_is_off_unless_enabled(tmp_path):
    p = tmp_path / "a.json"
    assert load_config(p) is None
    p.write_text(json.dumps({"enabled": False, "fall_precedence": True}))
    assert load_config(p) is None
    p.write_text(json.dumps({"enabled": True, "fall_precedence": True, "window_s": 4}))
    assert load_config(p) == ArbitrationConfig(True, False, 4.0)

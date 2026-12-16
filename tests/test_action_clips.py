"""Subject split and rule-specific labelling for KTH and UTD-MHAD."""

from __future__ import annotations

from scripts.action_clips import parse
from scripts.tune_fall_rule import for_rule


def test_split_by_subject() -> None:
    assert parse("person16_boxing_d1_uncomp.avi")["split"] == "tuning"
    assert parse("person17_walking_d2_uncomp.avi")["split"] == "test"
    assert parse("a27_s5_t1_color.avi") == {"source": "utd", "subject": 5, "action": "squat", "split": "tuning"}
    assert parse("a27_s6_t1_color.avi")["split"] == "test"
    assert parse("a1_s1_t1_color.avi") is None


def test_rule_labels_only_use_relevant_actions() -> None:
    clips = [{"action": a} for a in ("squat", "walking", "boxing", "sit_stand")]
    assert [(c["action"], c["label"]) for c in for_rule(clips, "crouch")] == [("squat", 1), ("walking", 0), ("sit_stand", 0)]
    assert [c["label"] for c in for_rule(clips, "aggressive_motion")] == [0, 1, 0]

"""Unit tests for `src.person.pose_rules` and `scripts/eval_pose_rules.py`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.eval_pose_rules import evaluate_pose_json_dir, main as eval_pose_cli_main
from src.person.pose_rules import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    evaluate_track_pose,
    load_pose_rules_config,
)


def _make_standing_skeleton(num_frames: int = 30, scale: float = 1.0) -> np.ndarray:
    """Build a clean upright standing COCO-17 sequence `[T, 17, 3]`."""
    kpts = np.zeros((num_frames, 17, 3), dtype=np.float64)
    # Set high confidence for all 17 joints.
    kpts[:, :, 2] = 0.95

    # Upright person centered at x=200, torso length = 100 px (shoulders y=100, hips y=200).
    base = {
        NOSE: (200.0, 70.0),
        1: (192.0, 62.0),
        2: (208.0, 62.0),
        3: (184.0, 68.0),
        4: (216.0, 68.0),
        LEFT_SHOULDER: (175.0, 100.0),
        RIGHT_SHOULDER: (225.0, 100.0),  # shoulder width = 50 px
        7: (165.0, 150.0),
        8: (235.0, 150.0),
        LEFT_WRIST: (165.0, 195.0),
        RIGHT_WRIST: (235.0, 195.0),
        LEFT_HIP: (180.0, 200.0),
        RIGHT_HIP: (220.0, 200.0),
        LEFT_KNEE: (180.0, 270.0),
        RIGHT_KNEE: (220.0, 270.0),
        LEFT_ANKLE: (180.0, 340.0),
        RIGHT_ANKLE: (220.0, 340.0),
    }
    for idx, (x, y) in base.items():
        kpts[:, idx, 0] = x * scale
        kpts[:, idx, 1] = y * scale
    return kpts


def test_standing_sequence_triggers_no_distress() -> None:
    """Normal standing skeleton should evaluate to 'no' on every rule."""
    cfg = load_pose_rules_config()
    kpts = _make_standing_skeleton(num_frames=30)
    res = evaluate_track_pose(kpts, fps=30.0, config=cfg)

    assert res.fall.state == "no"
    assert res.crouch.state == "no"
    assert res.hands_over_face.state == "no"
    assert res.aggressive_motion.state == "no"
    assert res.overall_state == "no"
    assert 0.0 <= res.overall_score < 0.5


def test_fall_sequence_triggers_fall_and_slow_tilt_does_not() -> None:
    """Rapid torso tilt + hip drop within 1s triggers fall; slow tilt does not."""
    cfg = load_pose_rules_config()

    # Fast fall over 10 frames (~0.33 s at 30 fps): hips drop 130 px (> 1.3 torso lengths)
    # and torso rotates from upright (0 deg) to near-horizontal (~80 deg).
    kpts_fall = _make_standing_skeleton(num_frames=30)
    for t in range(15, 30):
        prog = min(1.0, (t - 14) / 8.0)
        hip_y = 200.0 + 130.0 * prog
        kpts_fall[t, [LEFT_HIP, RIGHT_HIP], 1] = hip_y
        # Rotate torso sideways/horizontal: shoulders move right by 95 px and down to hip_y - 15
        kpts_fall[t, LEFT_SHOULDER, 0] = 175.0 + 95.0 * prog
        kpts_fall[t, RIGHT_SHOULDER, 0] = 225.0 + 95.0 * prog
        kpts_fall[t, [LEFT_SHOULDER, RIGHT_SHOULDER], 1] = (100.0 * (1.0 - prog)) + (
            (hip_y - 15.0) * prog
        )

    res_fall = evaluate_track_pose(kpts_fall, fps=30.0, config=cfg)
    assert res_fall.fall.state == "yes"
    assert 0.5 <= res_fall.fall.score <= 1.0

    # Tilted torso WITHOUT fast hip drop (lying still horizontally from frame 0) -> no fall.
    kpts_lying = _make_standing_skeleton(num_frames=30)
    kpts_lying[:, LEFT_SHOULDER, :] = [280.0, 200.0, 0.95]
    kpts_lying[:, RIGHT_SHOULDER, :] = [280.0, 220.0, 0.95]
    kpts_lying[:, LEFT_HIP, :] = [180.0, 200.0, 0.95]
    kpts_lying[:, RIGHT_HIP, :] = [180.0, 220.0, 0.95]
    res_lying = evaluate_track_pose(kpts_lying, fps=30.0, config=cfg)
    assert res_lying.fall.state == "no"


def test_crouch_sequence_and_single_visible_leg_fallback() -> None:
    """Deep knee bend (<90 deg) triggers crouch even when one leg is missing."""
    cfg = load_pose_rules_config()
    kpts = _make_standing_skeleton(num_frames=20)
    # Push knees forward (+70 x, +20 y) and keep ankles under hips -> ~55 deg knee angle.
    kpts[5:15, LEFT_KNEE, 0] = 250.0
    kpts[5:15, RIGHT_KNEE, 0] = 290.0
    kpts[5:15, [LEFT_KNEE, RIGHT_KNEE], 1] = 260.0
    kpts[5:15, LEFT_ANKLE, 1] = 290.0
    kpts[5:15, RIGHT_ANKLE, 1] = 290.0

    res = evaluate_track_pose(kpts, fps=30.0, config=cfg)
    assert res.crouch.state == "yes"
    assert res.crouch.score >= 0.5

    # Hide right leg completely (conf < conf_min); visible left leg must still trigger yes.
    kpts[:, [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE], 2] = 0.05
    res_one_leg = evaluate_track_pose(kpts, fps=30.0, config=cfg)
    assert res_one_leg.crouch.state == "yes"


def test_hands_over_face_and_aggressive_motion() -> None:
    """Wrist near nose triggers hands_over_face; rapid wrist swing triggers aggressive_motion."""
    cfg = load_pose_rules_config()

    # Hands over face: nose at (200, 70), shoulder_width=50 -> dist < 30 px triggers rule.
    kpts_face = _make_standing_skeleton(num_frames=20)
    kpts_face[8:15, LEFT_WRIST, :2] = [195.0, 75.0]
    res_face = evaluate_track_pose(kpts_face, fps=30.0, config=cfg)
    assert res_face.hands_over_face.state == "yes"
    assert res_face.hands_over_face.score >= 0.5

    # Aggressive motion: swing right wrist back and forth by 60 px/frame at 30 fps
    # -> 1800 px/s = 18 torso lengths/s (>> 2.5 threshold).
    kpts_swing = _make_standing_skeleton(num_frames=20)
    for t in range(5, 15):
        kpts_swing[t, RIGHT_WRIST, 0] = 235.0 + (60.0 if t % 2 == 0 else -60.0)
    res_swing = evaluate_track_pose(kpts_swing, fps=30.0, config=cfg)
    assert res_swing.aggressive_motion.state == "yes"
    assert res_swing.aggressive_motion.score >= 0.5


def test_resolution_invariance_via_torso_normalization() -> None:
    """Scaling all coordinates by 2.5x must keep rule states and scores unchanged."""
    cfg = load_pose_rules_config()
    kpts_1x = _make_standing_skeleton(num_frames=25, scale=1.0)
    kpts_1x[10:20, LEFT_WRIST, :2] = [195.0, 75.0]  # hands_over_face

    kpts_25x = _make_standing_skeleton(num_frames=25, scale=2.5)
    kpts_25x[10:20, LEFT_WRIST, :2] = [195.0 * 2.5, 75.0 * 2.5]

    res_1x = evaluate_track_pose(kpts_1x, fps=30.0, config=cfg)
    res_25x = evaluate_track_pose(kpts_25x, fps=30.0, config=cfg)

    assert res_1x.hands_over_face.state == res_25x.hands_over_face.state == "yes"
    assert res_1x.hands_over_face.score == pytest.approx(res_25x.hands_over_face.score)
    assert res_1x.crouch.score == pytest.approx(res_25x.crouch.score)


def test_missing_keypoints_return_unknown_never_no() -> None:
    """When required keypoints fall below conf_min, rules MUST return 'unknown'."""
    cfg = load_pose_rules_config()

    # 1. Missing all keypoints -> every rule unknown.
    kpts_empty = np.zeros((15, 17, 3), dtype=np.float64)
    res_empty = evaluate_track_pose(kpts_empty, fps=30.0, config=cfg)
    assert res_empty.fall.state == "unknown"
    assert res_empty.crouch.state == "unknown"
    assert res_empty.hands_over_face.state == "unknown"
    assert res_empty.aggressive_motion.state == "unknown"
    assert res_empty.overall_state == "unknown"

    # 2. Missing knees/ankles -> crouch must be unknown (while other rules stay evaluable).
    kpts_no_legs = _make_standing_skeleton(num_frames=15)
    kpts_no_legs[:, [LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE], 2] = 0.1
    res_no_legs = evaluate_track_pose(kpts_no_legs, fps=30.0, config=cfg)
    assert res_no_legs.crouch.state == "unknown"
    assert res_no_legs.fall.state == "no"

    # 3. Missing nose or one shoulder -> hands_over_face must be unknown.
    kpts_no_nose = _make_standing_skeleton(num_frames=15)
    kpts_no_nose[:, NOSE, 2] = 0.0
    assert evaluate_track_pose(kpts_no_nose, fps=30.0, config=cfg).hands_over_face.state == "unknown"

    kpts_one_sh = _make_standing_skeleton(num_frames=15)
    kpts_one_sh[:, RIGHT_SHOULDER, 2] = 0.0
    assert (
        evaluate_track_pose(kpts_one_sh, fps=30.0, config=cfg).hands_over_face.state
        == "unknown"
    )


def test_eval_pose_rules_cli_and_test_guard(tmp_path: Path) -> None:
    """`eval_pose_rules.py` writes precision/recall/CM and refuses test without freeze flag."""
    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    out_dir = tmp_path / "results"

    # Clip 0: standing (normal = 0)
    k_norm = _make_standing_skeleton(num_frames=20)
    (clip_dir / "clip_0_norm.json").write_text(
        json.dumps({"label": 0, "fps": 30.0, "keypoints": k_norm.tolist()}),
        encoding="utf-8",
    )

    # Clip 1: hands over face (distress = 1)
    k_dist = _make_standing_skeleton(num_frames=20)
    k_dist[5:12, LEFT_WRIST, :2] = [195.0, 75.0]
    (clip_dir / "clip_1_dist.json").write_text(
        json.dumps({"label": 1, "fps": 30.0, "keypoints": k_dist.tolist()}),
        encoding="utf-8",
    )

    # Must refuse `--split test` without `--thresholds_frozen`.
    with pytest.raises(PermissionError, match="thresholds_frozen"):
        evaluate_pose_json_dir(
            input_dir=clip_dir,
            split="test",
            clip_set="syn_distress_v1",
            output_dir=out_dir,
            thresholds_frozen=False,
        )

    code = eval_pose_cli_main(
        [
            "--input_dir",
            str(clip_dir),
            "--split",
            "test",
            "--clip_set",
            "syn_distress_v1",
            "--output_dir",
            str(out_dir),
        ]
    )
    assert code != 0

    # Allowed when --thresholds_frozen is supplied.
    res = evaluate_pose_json_dir(
        input_dir=clip_dir,
        split="test",
        clip_set="syn_distress_v1",
        output_dir=out_dir,
        thresholds_frozen=True,
    )
    assert res["data_source"] == "syn_distress_v1"
    assert res["metrics"]["precision"] == pytest.approx(1.0)
    assert res["metrics"]["recall"] == pytest.approx(1.0)
    assert res["metrics"]["confusion_matrix"] == [[1, 0], [0, 1]]
    assert (out_dir / "pose_rules_test_syn_distress_v1.json").is_file()


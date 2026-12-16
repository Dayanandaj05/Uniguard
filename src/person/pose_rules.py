"""Rule-based distress detection on COCO-17 keypoint tracks from YOLOv8-pose.

COCO-17 keypoint indices (CONTEXT.md section 12):
    0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear,
    5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow,
    9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip,
    13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle.

Design choices (viva notes):
1. Confidence gate: any keypoint with `conf < conf_min` (or non-finite coords) is
   treated as missing. Unlike P2 (which failed open by returning "No Distress"
   when pose failed), UniGuard returns state `"unknown"` whenever required
   keypoints are missing so downstream fusion can tell missing from safe.
2. Scale invariance: distances and velocities are normalized by torso length
   (or shoulder width for `hands_over_face`) rather than raw pixels so rules
   stay invariant across camera resolutions and subject distances.
3. No hard-coded thresholds: all numeric thresholds live in
   `configs/pose_rules.yaml` and are explicitly marked as starting points.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
import yaml

RuleState = Literal["yes", "no", "unknown"]

DEFAULT_POSE_RULES_PATH: Path = (
    Path(__file__).resolve().parents[2] / "configs" / "pose_rules.yaml"
)

# COCO-17 keypoint indices
NOSE = 0
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


@dataclass(frozen=True)
class RuleResult:
    """Window-level and per-frame evaluation result for a single distress rule."""

    state: RuleState
    score: float
    frame_states: list[RuleState]
    frame_scores: list[float]


@dataclass(frozen=True)
class TrackPoseResult:
    """Combined pose-rule outputs across all four distress cues for one track."""

    fps: float
    num_frames: int
    ref_torso_length_px: float | None
    fall: RuleResult
    crouch: RuleResult
    hands_over_face: RuleResult
    aggressive_motion: RuleResult
    overall_state: RuleState
    overall_score: float

    def to_dict(self) -> dict[str, Any]:
        """Convert nested dataclasses into a JSON-serializable dictionary."""
        return asdict(self)


def load_pose_rules_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load threshold configuration from `configs/pose_rules.yaml`."""
    path = Path(config_path) if config_path is not None else DEFAULT_POSE_RULES_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Pose rules config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in pose rules config '{path}'.")
    return cfg


def _valid_mask(keypoints: np.ndarray, conf_min: float) -> np.ndarray:
    """Return boolean mask [T, 17] where coordinates are finite and conf >= conf_min."""
    finite_xy = np.isfinite(keypoints[..., 0]) & np.isfinite(keypoints[..., 1])
    finite_c = np.isfinite(keypoints[..., 2])
    return finite_xy & finite_c & (keypoints[..., 2] >= conf_min)


def _midpoint_or_single(
    pts: np.ndarray, valid: np.ndarray, idx_a: int, idx_b: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute midpoint of two paired joints, falling back to single visible joint."""
    va = valid[:, idx_a]
    vb = valid[:, idx_b]
    both = va & vb
    only_a = va & ~vb
    only_b = ~va & vb

    has_any = va | vb
    out = np.full((pts.shape[0], 2), np.nan, dtype=np.float64)
    out[both] = 0.5 * (pts[both, idx_a, :2] + pts[both, idx_b, :2])
    out[only_a] = pts[only_a, idx_a, :2]
    out[only_b] = pts[only_b, idx_b, :2]
    return out, has_any


def _joint_angle_deg(h: np.ndarray, k: np.ndarray, a: np.ndarray) -> float | None:
    """Compute interior angle H-K-A in degrees via law of cosines."""
    v1 = h - k
    v2 = a - k
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _aggregate_window_rule(
    frame_states: list[RuleState],
    frame_scores: list[float],
) -> RuleResult:
    """Aggregate frame-level states/scores into a single window decision.

    If at least one frame fires `"yes"`, the window state is `"yes"`.
    If no frame fires `"yes"` and at least one frame was evaluable (`"no"`),
    the window state is `"no"`. Only if every frame is `"unknown"` does the
    window return `"unknown"` (never failing open to `"no"`).
    """
    if any(s == "yes" for s in frame_states):
        win_state: RuleState = "yes"
        valid_scores = [sc for st, sc in zip(frame_states, frame_scores) if st != "unknown"]
        win_score = float(max(valid_scores)) if valid_scores else 0.0
    elif any(s == "no" for s in frame_states):
        win_state = "no"
        valid_scores = [sc for st, sc in zip(frame_states, frame_scores) if st == "no"]
        win_score = float(max(valid_scores)) if valid_scores else 0.0
    else:
        win_state = "unknown"
        win_score = 0.0

    return RuleResult(
        state=win_state,
        score=win_score,
        frame_states=frame_states,
        frame_scores=frame_scores,
    )


def _eval_fall(
    shoulder_mid: np.ndarray,
    has_shoulder: np.ndarray,
    hip_mid: np.ndarray,
    has_hip: np.ndarray,
    torso_lengths: np.ndarray,
    ref_torso_len: float | None,
    fps: float,
    cfg: Mapping[str, Any],
) -> RuleResult:
    """Evaluate fall rule: torso angle > fall_angle_deg AND rapid hip drop in 1s."""
    num_frames = shoulder_mid.shape[0]
    fall_angle_deg = float(cfg["fall_angle_deg"])
    fall_drop_rate = float(cfg["fall_drop_rate"])
    fall_window_s = float(cfg["fall_window_seconds"])
    min_torso_px = float(cfg["min_torso_length_px"])

    win_frames = max(1, int(round(fall_window_s * fps)))
    frame_states: list[RuleState] = []
    frame_scores: list[float] = []

    for t in range(num_frames):
        if (
            ref_torso_len is None
            or ref_torso_len < min_torso_px
            or not has_shoulder[t]
            or not has_hip[t]
            or not np.isfinite(torso_lengths[t])
            or torso_lengths[t] < min_torso_px
        ):
            frame_states.append("unknown")
            frame_scores.append(0.0)
            continue

        # Image y increases downward, so upright vector from hip to shoulder has negative y.
        torso_vec = shoulder_mid[t] - hip_mid[t]
        cos_vert = float(np.clip((-torso_vec[1]) / torso_lengths[t], -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(cos_vert)))

        # Find maximum downward hip drop rate across valid prior frames in the 1s window.
        s_start = max(0, t - win_frames)
        best_drop_rate: float | None = None
        for s in range(s_start, t):
            if not has_hip[s]:
                continue
            dt = (t - s) / fps
            if dt <= 0.0:
                continue
            # Positive dy means hip moved downward in image coordinates.
            dy = float(hip_mid[t, 1] - hip_mid[s, 1])
            rate = max(0.0, dy / (ref_torso_len * dt))
            if best_drop_rate is None or rate > best_drop_rate:
                best_drop_rate = rate

        if best_drop_rate is None:
            frame_states.append("unknown")
            frame_scores.append(0.0)
            continue

        is_fall = (angle_deg > fall_angle_deg) and (best_drop_rate > fall_drop_rate)
        if is_fall:
            excess_a = (angle_deg - fall_angle_deg) / max(fall_angle_deg, 1e-6)
            excess_d = (best_drop_rate - fall_drop_rate) / max(fall_drop_rate, 1e-6)
            score = float(np.clip(0.5 + 0.5 * min(excess_a, excess_d), 0.5, 1.0))
            frame_states.append("yes")
            frame_scores.append(score)
        else:
            ratio_a = angle_deg / max(fall_angle_deg, 1e-6)
            ratio_d = best_drop_rate / max(fall_drop_rate, 1e-6)
            score = float(np.clip(0.49 * min(ratio_a, ratio_d), 0.0, 0.49))
            frame_states.append("no")
            frame_scores.append(score)

    return _aggregate_window_rule(frame_states, frame_scores)


def _eval_crouch(
    pts: np.ndarray,
    valid: np.ndarray,
    cfg: Mapping[str, Any],
    ref_torso_len: float | None = None,
) -> RuleResult:
    """Evaluate crouch: knee angle below crouch_angle_deg, or (torso upright) hips close to the ankles.

    The height cue covers front views, where a bent knee barely changes the 2D angle.
    """
    height_ratio = float(cfg.get("crouch_height_ratio", 0.0))
    crouch_angle_deg = float(cfg["crouch_angle_deg"])
    num_frames = pts.shape[0]
    frame_states: list[RuleState] = []
    frame_scores: list[float] = []

    for t in range(num_frames):
        leg_angles: list[float] = []
        for hip_i, knee_i, ankle_i in (
            (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
            (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
        ):
            if valid[t, hip_i] and valid[t, knee_i] and valid[t, ankle_i]:
                ang = _joint_angle_deg(
                    pts[t, hip_i, :2], pts[t, knee_i, :2], pts[t, ankle_i, :2]
                )
                if ang is not None:
                    leg_angles.append(ang)

        low_hips = False
        if height_ratio > 0 and ref_torso_len:
            sh = [i for i in (LEFT_SHOULDER, RIGHT_SHOULDER) if valid[t, i]]
            hp = [i for i in (LEFT_HIP, RIGHT_HIP) if valid[t, i]]
            an = [i for i in (LEFT_ANKLE, RIGHT_ANKLE) if valid[t, i]]
            if sh and hp and an:
                torso = pts[t, sh, :2].mean(0) - pts[t, hp, :2].mean(0)
                upright = -torso[1] > 0.7 * np.linalg.norm(torso)  # within about 45 deg of vertical
                drop = (pts[t, an, 1].mean() - pts[t, hp, 1].mean()) / ref_torso_len
                low_hips = bool(upright and drop < height_ratio)

        if low_hips:
            frame_states.append("yes")
            frame_scores.append(0.75)
            continue
        if not leg_angles:
            frame_states.append("unknown")
            frame_scores.append(0.0)
            continue

        min_angle = min(leg_angles)
        if min_angle < crouch_angle_deg:
            score = float(
                np.clip(
                    0.5 + 0.5 * (crouch_angle_deg - min_angle) / max(crouch_angle_deg, 1e-6),
                    0.5,
                    1.0,
                )
            )
            frame_states.append("yes")
            frame_scores.append(score)
        else:
            denom = max(180.0 - crouch_angle_deg, 1e-6)
            score = float(np.clip(0.49 * (180.0 - min_angle) / denom, 0.0, 0.49))
            frame_states.append("no")
            frame_scores.append(score)

    return _aggregate_window_rule(frame_states, frame_scores)


def _eval_hands_over_face(
    pts: np.ndarray,
    valid: np.ndarray,
    cfg: Mapping[str, Any],
) -> RuleResult:
    """Evaluate hands_over_face: wrist-to-nose distance < hand_face_ratio * shoulder_width."""
    hand_face_ratio = float(cfg["hand_face_ratio"])
    min_shoulder_px = float(cfg["min_shoulder_width_px"])
    num_frames = pts.shape[0]

    frame_states: list[RuleState] = []
    frame_scores: list[float] = []

    for t in range(num_frames):
        has_nose = bool(valid[t, NOSE])
        has_both_shoulders = bool(valid[t, LEFT_SHOULDER] and valid[t, RIGHT_SHOULDER])
        wrist_dists: list[float] = []

        if has_nose and has_both_shoulders:
            shoulder_w = float(
                np.linalg.norm(pts[t, LEFT_SHOULDER, :2] - pts[t, RIGHT_SHOULDER, :2])
            )
            if shoulder_w >= min_shoulder_px:
                for w_idx in (LEFT_WRIST, RIGHT_WRIST):
                    if valid[t, w_idx]:
                        dist = float(np.linalg.norm(pts[t, w_idx, :2] - pts[t, NOSE, :2]))
                        wrist_dists.append(dist / shoulder_w)

        if not wrist_dists:
            frame_states.append("unknown")
            frame_scores.append(0.0)
            continue

        min_ratio = min(wrist_dists)
        if min_ratio < hand_face_ratio:
            score = float(
                np.clip(
                    0.5 + 0.5 * (hand_face_ratio - min_ratio) / max(hand_face_ratio, 1e-6),
                    0.5,
                    1.0,
                )
            )
            frame_states.append("yes")
            frame_scores.append(score)
        else:
            score = float(
                np.clip(0.49 * (hand_face_ratio / max(min_ratio, 1e-6)), 0.0, 0.49)
            )
            frame_states.append("no")
            frame_scores.append(score)

    return _aggregate_window_rule(frame_states, frame_scores)


def _eval_aggressive_motion(
    pts: np.ndarray,
    valid: np.ndarray,
    ref_torso_len: float | None,
    fps: float,
    cfg: Mapping[str, Any],
) -> RuleResult:
    """Evaluate aggressive_motion: smoothed peak wrist speed normalized by torso length."""
    speed_thr = float(cfg["aggressive_speed_threshold"])
    smooth_k = max(1, int(cfg["aggressive_smooth_frames"]))
    min_torso_px = float(cfg["min_torso_length_px"])
    num_frames = pts.shape[0]

    raw_speeds = np.full(num_frames, np.nan, dtype=np.float64)
    if ref_torso_len is not None and ref_torso_len >= min_torso_px and num_frames >= 2:
        for t in range(1, num_frames):
            speeds_t: list[float] = []
            for w_idx in (LEFT_WRIST, RIGHT_WRIST):
                if valid[t - 1, w_idx] and valid[t, w_idx]:
                    disp = float(np.linalg.norm(pts[t, w_idx, :2] - pts[t - 1, w_idx, :2]))
                    speeds_t.append((disp * fps) / ref_torso_len)
            if speeds_t:
                raw_speeds[t] = max(speeds_t)

    frame_states: list[RuleState] = []
    frame_scores: list[float] = []
    half = smooth_k // 2

    for t in range(num_frames):
        if not np.isfinite(raw_speeds[t]):
            frame_states.append("unknown")
            frame_scores.append(0.0)
            continue

        lo = max(0, t - half)
        hi = min(num_frames, lo + smooth_k)
        window_vals = raw_speeds[lo:hi]
        valid_vals = window_vals[np.isfinite(window_vals)]
        smoothed = float(np.mean(valid_vals))

        if smoothed > speed_thr:
            score = float(
                np.clip(0.5 + 0.5 * (smoothed - speed_thr) / max(speed_thr, 1e-6), 0.5, 1.0)
            )
            frame_states.append("yes")
            frame_scores.append(score)
        else:
            score = float(np.clip(0.49 * (smoothed / max(speed_thr, 1e-6)), 0.0, 0.49))
            frame_states.append("no")
            frame_scores.append(score)

    return _aggregate_window_rule(frame_states, frame_scores)


def evaluate_track_pose(
    keypoints: np.ndarray,
    fps: float,
    config: Mapping[str, Any] | None = None,
) -> TrackPoseResult:
    """Evaluate all four pose distress rules on a track `[T, 17, 3]` array.

    Args:
        keypoints: Array of shape `[T, 17, 3]` `(x, y, confidence)` in COCO-17 order.
        fps: Video frame rate (must be > 0).
        config: Optional pre-loaded dict from `configs/pose_rules.yaml`.
    """
    pts = np.asarray(keypoints, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[1:] != (17, 3):
        raise ValueError(
            f"Expected keypoints of shape [T, 17, 3], got {tuple(pts.shape)}."
        )
    if pts.shape[0] == 0:
        raise ValueError("Keypoints sequence must contain at least 1 frame.")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}.")

    cfg = dict(config) if config is not None else load_pose_rules_config()
    conf_min = float(cfg["conf_min"])
    min_torso_px = float(cfg["min_torso_length_px"])

    valid = _valid_mask(pts, conf_min=conf_min)
    shoulder_mid, has_shoulder = _midpoint_or_single(
        pts, valid, LEFT_SHOULDER, RIGHT_SHOULDER
    )
    hip_mid, has_hip = _midpoint_or_single(pts, valid, LEFT_HIP, RIGHT_HIP)

    torso_lengths = np.full(pts.shape[0], np.nan, dtype=np.float64)
    both_mid = has_shoulder & has_hip
    if np.any(both_mid):
        torso_lengths[both_mid] = np.linalg.norm(
            shoulder_mid[both_mid] - hip_mid[both_mid], axis=1
        )

    valid_torso = torso_lengths[np.isfinite(torso_lengths) & (torso_lengths >= min_torso_px)]
    ref_torso_len: float | None = (
        float(np.median(valid_torso)) if valid_torso.size > 0 else None
    )

    fall_res = _eval_fall(
        shoulder_mid,
        has_shoulder,
        hip_mid,
        has_hip,
        torso_lengths,
        ref_torso_len,
        fps,
        cfg,
    )
    crouch_res = _eval_crouch(pts, valid, cfg, ref_torso_len)
    hands_res = _eval_hands_over_face(pts, valid, cfg)
    motion_res = _eval_aggressive_motion(pts, valid, ref_torso_len, fps, cfg)

    all_rules = (fall_res, crouch_res, hands_res, motion_res)
    if any(r.state == "yes" for r in all_rules):
        overall_state: RuleState = "yes"
        overall_score = float(max(r.score for r in all_rules if r.state != "unknown"))
    elif any(r.state == "no" for r in all_rules):
        overall_state = "no"
        overall_score = float(max(r.score for r in all_rules if r.state == "no"))
    else:
        overall_state = "unknown"
        overall_score = 0.0

    return TrackPoseResult(
        fps=float(fps),
        num_frames=int(pts.shape[0]),
        ref_torso_length_px=ref_torso_len,
        fall=fall_res,
        crouch=crouch_res,
        hands_over_face=hands_res,
        aggressive_motion=motion_res,
        overall_state=overall_state,
        overall_score=overall_score,
    )


"""Alert state machine (Normal / Potential / Critical) with hysteresis & cooldown."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from sklearn.metrics import precision_score, recall_score
import yaml

AlertLevel = Literal["Normal", "Potential", "Critical"]

DEFAULT_ALERTS_CONFIG_PATH: Path = (
    Path(__file__).resolve().parents[2] / "configs" / "alerts.yaml"
)

_LEVEL_RANK: dict[AlertLevel, int] = {
    "Normal": 0,
    "Potential": 1,
    "Critical": 2,
}


@dataclass(frozen=True)
class AlertConfig:
    """Configuration parameters loaded from `configs/alerts.yaml`."""

    t1_potential: float
    t2_critical: float
    release_threshold: float
    persistence_windows: int
    cooldown_seconds: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.release_threshold < self.t1_potential <= self.t2_critical <= 1.0):
            raise ValueError(
                "Alert thresholds must satisfy 0 <= release_threshold < t1_potential <= t2_critical <= 1. "
                f"Got release={self.release_threshold}, t1={self.t1_potential}, t2={self.t2_critical}."
            )
        if self.persistence_windows < 1:
            raise ValueError("persistence_windows must be >= 1.")
        if self.cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be >= 0.")


@dataclass
class _TrackState:
    """Internal per-track state tracked across sliding windows."""

    level: AlertLevel = "Normal"
    potential_streak: int = 0
    critical_streak: int = 0
    last_emit_ts: float | None = None
    last_emit_level: AlertLevel | None = None


@dataclass(frozen=True)
class AlertStepResult:
    """Result returned by `AlertStateMachine.update(...)` for one window."""

    timestamp_s: float
    track_key: str
    level: AlertLevel
    emit_alert: bool
    suppressed_reason: str | None
    potential_streak: int
    critical_streak: int
    fall_override: bool


def load_alerts_config(config_path: str | Path | None = None) -> AlertConfig:
    """Load `AlertConfig` from `configs/alerts.yaml`."""
    path = Path(config_path) if config_path is not None else DEFAULT_ALERTS_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Alerts config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in alerts config '{path}'.")

    return AlertConfig(
        t1_potential=float(raw["t1_potential"]),
        t2_critical=float(raw["t2_critical"]),
        release_threshold=float(raw["release_threshold"]),
        persistence_windows=int(raw["persistence_windows"]),
        cooldown_seconds=float(raw["cooldown_seconds"]),
    )


def select_thresholds_for_recall(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    target_recall: float = 0.90,
    critical_precision_floor: float = 0.85,
) -> tuple[float, float]:
    """Choose `(T1, T2)` on labelled validation scores for a stated target recall.

    T1 (Potential) is the highest threshold achieving `recall >= target_recall`
    (maximizing precision among valid thresholds). T2 (Critical) is chosen >= T1
    targeting `precision >= critical_precision_floor`, or the 75th percentile of
    true-positive scores above T1 if that precision floor is unreachable.
    """
    y_true = np.asarray(labels, dtype=np.int64).ravel()
    y_score = np.asarray(scores, dtype=np.float64).ravel()
    if y_true.shape[0] != y_score.shape[0] or y_true.size == 0:
        raise ValueError("labels and scores must be non-empty and equal length.")
    if not (0.0 < target_recall <= 1.0):
        raise ValueError("target_recall must be in (0, 1].")

    candidates = np.unique(np.sort(y_score))

    best_t1: float | None = None
    best_prec = -1.0
    for thr in candidates:
        preds = (y_score >= thr).astype(np.int64)
        rec = float(recall_score(y_true, preds, zero_division=0))
        prec = float(precision_score(y_true, preds, zero_division=0))
        if rec >= target_recall:
            if prec > best_prec or (np.isclose(prec, best_prec) and float(thr) > (best_t1 or 0.0)):
                best_prec = prec
                best_t1 = float(thr)

    if best_t1 is None:
        pos_scores = y_score[y_true == 1]
        best_t1 = float(np.min(pos_scores)) if pos_scores.size > 0 else float(np.min(y_score))

    # Select T2 >= T1 seeking high precision for Critical alerts.
    high_candidates = candidates[candidates >= best_t1]
    best_t2: float | None = None
    best_t2_rec = -1.0
    for thr in high_candidates:
        preds = (y_score >= thr).astype(np.int64)
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        if prec >= critical_precision_floor and rec > best_t2_rec:
            best_t2_rec = rec
            best_t2 = float(thr)

    if best_t2 is None:
        pos_above = y_score[(y_true == 1) & (y_score >= best_t1)]
        if pos_above.size > 0:
            best_t2 = float(np.quantile(pos_above, 0.75))
        else:
            best_t2 = float(min(1.0, best_t1 + 0.15))

    best_t1 = float(np.clip(best_t1, 0.0, 1.0))
    best_t2 = float(np.clip(max(best_t1, best_t2), 0.0, 1.0))
    return best_t1, best_t2


class AlertStateMachine:
    """Graded alert state machine with persistence, fall bypass, hysteresis, and cooldown."""

    def __init__(self, config: AlertConfig | Mapping[str, Any] | None = None) -> None:
        if config is None:
            self.cfg = load_alerts_config()
        elif isinstance(config, AlertConfig):
            self.cfg = config
        else:
            self.cfg = AlertConfig(
                t1_potential=float(config["t1_potential"]),
                t2_critical=float(config["t2_critical"]),
                release_threshold=float(config["release_threshold"]),
                persistence_windows=int(config["persistence_windows"]),
                cooldown_seconds=float(config["cooldown_seconds"]),
            )
        self._tracks: dict[str, _TrackState] = {}

    def reset(self) -> None:
        """Clear all tracked per-person state."""
        self._tracks.clear()

    def update(
        self,
        *,
        timestamp_s: float,
        p_abnormal: float,
        fall_fired: bool = False,
        track_id: int | str | None = None,
    ) -> AlertStepResult:
        """Advance the state machine by one sliding window for a track (or scene)."""
        key = "__scene__" if track_id is None else str(track_id)
        st = self._tracks.setdefault(key, _TrackState())
        prev_level = st.level

        # Update consecutive exceedance streaks.
        if p_abnormal >= self.cfg.t2_critical:
            st.critical_streak += 1
            st.potential_streak += 1
        elif p_abnormal >= self.cfg.t1_potential:
            st.critical_streak = 0
            st.potential_streak += 1
        else:
            st.critical_streak = 0
            st.potential_streak = 0

        # Determine next state with fall bypass, persistence, and release hysteresis.
        if fall_fired or st.critical_streak >= self.cfg.persistence_windows:
            next_level: AlertLevel = "Critical"
        elif st.potential_streak >= self.cfg.persistence_windows:
            # Stay Critical if already Critical and not yet released below release_threshold.
            next_level = (
                "Critical"
                if prev_level == "Critical" and p_abnormal >= self.cfg.release_threshold
                else "Potential"
            )
        elif prev_level != "Normal" and p_abnormal >= self.cfg.release_threshold:
            # Hysteresis: hold active alert until P(abnormal) drops below release_threshold.
            next_level = prev_level
        else:
            next_level = "Normal"

        st.level = next_level

        emit_alert = False
        suppressed_reason: str | None = None

        if next_level != "Normal":
            is_new_or_escalation = _LEVEL_RANK[next_level] > _LEVEL_RANK[prev_level]
            if not is_new_or_escalation:
                suppressed_reason = "already_active"
            else:
                in_cooldown = (
                    st.last_emit_ts is not None
                    and (timestamp_s - st.last_emit_ts) < self.cfg.cooldown_seconds
                )
                # Escalating Potential -> Critical on an active track emits immediately;
                # re-triggering at same/lower severity after a release honors cooldown.
                is_escalation_within_episode = (
                    prev_level == "Potential" and next_level == "Critical"
                )
                if in_cooldown and not is_escalation_within_episode:
                    suppressed_reason = "cooldown"
                else:
                    emit_alert = True
                    st.last_emit_ts = float(timestamp_s)
                    st.last_emit_level = next_level

        return AlertStepResult(
            timestamp_s=float(timestamp_s),
            track_key=key,
            level=next_level,
            emit_alert=emit_alert,
            suppressed_reason=suppressed_reason,
            potential_streak=st.potential_streak,
            critical_streak=st.critical_streak,
            fall_override=bool(fall_fired),
        )

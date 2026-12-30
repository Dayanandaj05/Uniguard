"""Tests for fusion, alert state machine, attribution, alert record, and Telegram."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
from urllib import error as urllib_error

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.actions.alert_record import build_alert_record, save_alert_record
from src.actions.telegram import format_alert_message, main as telegram_cli_main, send_telegram_alert
from src.common.paths import ReadOnlyDataRootError
from src.fusion.alerts import (
    AlertConfig,
    AlertStateMachine,
    load_alerts_config,
    select_thresholds_for_recall,
)
from src.fusion.attribution import attribute_alert, attribute_pose_event, attribute_violence_event
from src.fusion.fusion import FEATURE_NAMES, FusionModel, grouped_kfold_oof
from tests.test_pose_rules import _make_standing_skeleton


def test_fusion_missing_masks_and_grouped_cv(tmp_path: Path) -> None:
    """Fusion trains per available-feature mask and saves OOF CSV + coefficients JSON."""
    rng = np.random.default_rng(42)
    n = 60
    groups = np.repeat(np.arange(15), 4)
    y = np.array([g % 2 for g in groups], dtype=np.int64)

    X = np.column_stack(
        [
            np.clip(y * 0.6 + rng.uniform(0.0, 0.35, size=n), 0.0, 1.0),
            np.clip(y * 0.55 + rng.uniform(0.0, 0.4, size=n), 0.0, 1.0),
            np.clip(y * 0.5 + rng.uniform(0.0, 0.4, size=n), 0.0, 1.0),
            np.clip(y * 0.4 + rng.uniform(0.0, 0.4, size=n), 0.0, 1.0),
            rng.integers(1, 6, size=n).astype(np.float64),
        ]
    )
    # Simulate Tier-1-only subset (missing own_violence_score on last 20 rows).
    X[40:, 0] = np.nan

    res = grouped_kfold_oof(
        X,
        y,
        groups,
        n_splits=5,
        seed=42,
        output_dir=tmp_path,
        data_source="synthetic_fusion_test",
    )

    oof_csv = Path(res["oof_csv"])
    model_json = Path(res["model_json"])
    assert oof_csv.is_file()
    assert model_json.is_file()

    oof_df = pd.read_csv(oof_csv, dtype={"mask_key": str})
    assert len(oof_df) == n
    assert set(oof_df["mask_key"]) == {"11111", "01111"}
    assert oof_df["score"].between(0.0, 1.0).all()

    meta = json.loads(model_json.read_text(encoding="utf-8"))
    assert meta["data_source"] == "synthetic_fusion_test"
    assert meta["feature_names"] == list(FEATURE_NAMES)
    assert "11111" in meta["submodels"]
    assert "01111" in meta["submodels"]

    # Fallback subset prediction when a test sample misses both violence scores -> uses 01111?
    # Missing person_count on a 11110 sample when only 11111 and 01111 exist -> incompatible unless subset matches;
    # test unseen mask "11111" with extra NaN? No, test unseen mask "11111" vs subset:
    # if sample has (True, True, True, True, True) and another has (True, True, True, True, True) it matches 11111;
    # if sample has (True, False, False, False, False) when 01111 exists -> incompatible raises KeyError.
    loaded = FusionModel.load(tmp_path / "fusion_model.joblib")
    p_check = loaded.predict_proba(X[:5])
    assert p_check.shape == (5,)


def test_alert_state_machine_persistence_single_spike_hysteresis_dedupe_cooldown() -> None:
    """Verify persistence, single-spike rejection, hysteresis, dedupe, cooldown, and fall bypass."""
    cfg = replace(load_alerts_config(), t1_potential=0.45, t2_critical=0.75, release_threshold=0.30)
    sm = AlertStateMachine(cfg)

    # 1. Single spike above T2 does NOT alert.
    r1 = sm.update(timestamp_s=0.0, p_abnormal=0.90, track_id=1)
    assert r1.level == "Normal"
    assert not r1.emit_alert
    r2 = sm.update(timestamp_s=2.5, p_abnormal=0.10, track_id=1)
    assert r2.level == "Normal"
    assert not r2.emit_alert

    # 2. Persistence (2 consecutive >= T1) -> Potential alert emitted ONCE (dedupe).
    assert sm.update(timestamp_s=5.0, p_abnormal=0.55, track_id=1).level == "Normal"
    r_pot = sm.update(timestamp_s=7.5, p_abnormal=0.55, track_id=1)
    assert r_pot.level == "Potential"
    assert r_pot.emit_alert

    r_dedupe = sm.update(timestamp_s=10.0, p_abnormal=0.55, track_id=1)
    assert r_dedupe.level == "Potential"
    assert not r_dedupe.emit_alert
    assert r_dedupe.suppressed_reason == "already_active"

    # 3. Hysteresis: dip below T1 (0.45) but >= release_threshold (0.30) stays Potential.
    r_hyst = sm.update(timestamp_s=12.5, p_abnormal=0.35, track_id=1)
    assert r_hyst.level == "Potential"
    assert not r_hyst.emit_alert

    # Drop below release_threshold -> returns to Normal.
    r_rel = sm.update(timestamp_s=15.0, p_abnormal=0.20, track_id=1)
    assert r_rel.level == "Normal"
    assert not r_rel.emit_alert

    # 4. Fall bypasses persistence immediately -> Critical on single window.
    sm_fall = AlertStateMachine(
        AlertConfig(
            t1_potential=0.45,
            t2_critical=0.75,
            release_threshold=0.30,
            persistence_windows=2,
            cooldown_seconds=30.0,
        )
    )
    r_fall = sm_fall.update(timestamp_s=0.0, p_abnormal=0.20, fall_fired=True, track_id=3)
    assert r_fall.level == "Critical"
    assert r_fall.emit_alert
    assert r_fall.fall_override

    # Release track 3 at t=5.0, then re-trigger fall at t=15.0 (< 30s cooldown) -> suppressed.
    assert sm_fall.update(timestamp_s=5.0, p_abnormal=0.10, fall_fired=False, track_id=3).level == "Normal"
    r_cd = sm_fall.update(timestamp_s=15.0, p_abnormal=0.20, fall_fired=True, track_id=3)
    assert r_cd.level == "Critical"
    assert not r_cd.emit_alert
    assert r_cd.suppressed_reason == "cooldown"

    # Independent track 5 at t=15.0 is NOT blocked by track 3's cooldown.
    r_other = sm_fall.update(timestamp_s=15.0, p_abnormal=0.20, fall_fired=True, track_id=5)
    assert r_other.emit_alert

    # Track 3 after cooldown (>= 30s) emits again.
    assert sm_fall.update(timestamp_s=20.0, p_abnormal=0.10, fall_fired=False, track_id=3).level == "Normal"
    r_after = sm_fall.update(timestamp_s=31.0, p_abnormal=0.20, fall_fired=True, track_id=3)
    assert r_after.emit_alert


def test_select_thresholds_for_recall() -> None:
    """Selected T1 achieves at least target recall and T2 >= T1."""
    labels = np.array([0] * 20 + [1] * 20)
    scores = np.concatenate([np.linspace(0.05, 0.50, 20), np.linspace(0.40, 0.95, 20)])
    t1, t2 = select_thresholds_for_recall(labels, scores, target_recall=0.90)
    assert 0.0 <= t1 <= t2 <= 1.0
    achieved_recall = float(np.mean(scores[labels == 1] >= t1))
    assert achieved_recall >= 0.90


def test_heuristic_attribution_pose_and_violence() -> None:
    """Pose picks fastest keypoint track; violence picks closest pair; both labeled heuristic."""
    k_slow = _make_standing_skeleton(num_frames=10)
    k_fast = _make_standing_skeleton(num_frames=10)
    k_fast[3:7, 10, 0] += 80.0  # rapid wrist displacement on track 7

    pose_attr = attribute_pose_event({2: k_slow, 7: k_fast}, fps=30.0)
    assert pose_attr["track_id"] == "7"
    assert "heuristic attribution" in pose_attr["attribution_label"].lower()
    assert "heuristic attribution" in pose_attr["reason"].lower()

    # Violence: tracks 1 and 2 overlap closely while track 9 is far away.
    boxes_1 = np.tile([100.0, 100.0, 160.0, 220.0], (8, 1))
    boxes_2 = np.tile([140.0, 105.0, 200.0, 225.0], (8, 1))
    boxes_9 = np.tile([600.0, 100.0, 660.0, 220.0], (8, 1))
    viol_attr = attribute_violence_event({1: boxes_1, 2: boxes_2, 9: boxes_9})
    assert set(viol_attr["track_ids"]) == {"1", "2"}
    assert "heuristic attribution" in viol_attr["attribution_label"].lower()

    dispatched = attribute_alert(category="violence", track_boxes={1: boxes_1, 2: boxes_2})
    assert dispatched["attribution_label"] == "heuristic attribution"


def test_alert_record_and_telegram_dry_run_no_network_and_no_token_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Alert record persists outside data_root; Telegram dry-run never calls urlopen."""
    rec = build_alert_record(
        category="violence",
        level="Critical",
        track_id="1,2",
        expert_scores={"fusion": 0.91, "violence": 0.88},
        rule_fired="t2_persistence",
        clip_path="outputs/alerts/clip_001.mp4",
        crop_path="outputs/alerts/crop_001.jpg",
    )
    assert set(rec.keys()) >= {
        "timestamp",
        "category",
        "level",
        "track_id",
        "expert_scores",
        "rule_fired",
        "clip_path",
        "crop_path",
    }

    saved = save_alert_record(rec, tmp_path / "alerts", data_root=tmp_path / "data")
    assert saved.is_file()

    with pytest.raises(ReadOnlyDataRootError):
        save_alert_record(rec, tmp_path / "data" / "alerts", data_root=tmp_path / "data")

    msg = format_alert_message(rec)
    secret_token = "123456:SECRET_TEST_TOKEN_DO_NOT_LOG"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999999")

    with patch("src.actions.telegram.urllib_request.urlopen") as mock_urlopen:
        out = send_telegram_alert(msg)  # default dry_run=True
        assert out["dry_run"] is True
        assert out["sent"] is False
        mock_urlopen.assert_not_called()

        # CLI default is also --dry-run.
        assert telegram_cli_main(["--message", msg]) == 0
        mock_urlopen.assert_not_called()

    captured = capsys.readouterr()
    assert secret_token not in captured.out
    assert secret_token not in captured.err

    # Even if --send fails with a URLError containing the token, token must be scrubbed.
    with patch(
        "src.actions.telegram.urllib_request.urlopen",
        side_effect=urllib_error.URLError(f"Failed calling https://api.telegram.org/bot{secret_token}/sendMessage"),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            send_telegram_alert(msg, dry_run=False)
        assert secret_token not in str(exc_info.value)


def test_evidence_banner_uses_plain_words_and_never_model_names() -> None:
    from src.actions.evidence import banner_lines

    alert = {"module": "Violence", "level": "Critical", "rule_fired": "violence score 1.00 (VideoMAE-Base)",
             "attribution": {"attribution_label": "could not tell who"}}
    assert banner_lines(alert, [], "", False) == ["Violence: critical alert", "Could not tell who"]
    fall = {"module": "Distress", "cue": "fall", "level": "Potential", "attribution": {"attribution_label": "heuristic attribution"}}
    assert banner_lines(fall, ["2"], "", False) == ["Fall: potential alert", "Person 2 (heuristic attribution)"]
    assert banner_lines(fall, ["2"], "", True)[0] == "Before the event"

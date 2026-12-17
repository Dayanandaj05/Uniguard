"""Video -> tracks -> windows -> scores -> alerts.

P(abnormal) comes from the logistic-regression fusion when the model and both violence scores are
available, else from the larger of the own violence score and the fall score. A detected fall is
always Critical. Only fall detection contributes to alerts: the other pose rules are logged but have no evaluation data.
A missing violence scorer is recorded as null, never as 0.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Mapping

import numpy as np

from src.actions.alert_record import build_alert_record
from src.features.windows import window_bounds
from src.fusion.alerts import AlertStateMachine
from src.fusion.attribution import attribute_violence_event
from src.person.fall_classifier import track_features
from src.person.pose_rules import evaluate_track_pose, load_pose_rules_config

# (window index) -> (violence score, mean attention or None)
ViolenceFn = Callable[[int], "tuple[float, np.ndarray | None]"]


def _boxes_array(boxes: list, start: int, end: int) -> np.ndarray:
    return np.array([b if b is not None else [np.nan] * 4 for b in boxes[start:end]], dtype=float)


def analyse(tracked: Mapping[str, Any], violence: ViolenceFn | None = None,
            pose_cfg: Mapping[str, Any] | None = None, alert_cfg: Any = None,
            extras: Callable[[int], "tuple[float, float]"] | None = None, fusion: Any = None,
            fall_model: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Score every window of a `track_video` result and run the alert state machine."""
    fps, n = float(tracked["fps"]), int(tracked["num_frames"])
    pose_cfg = pose_cfg or load_pose_rules_config()
    machine = AlertStateMachine(alert_cfg)
    bounds = window_bounds(n, fps)
    if len(bounds) == 1:  # a single window cannot show persistence, so it decides on its own
        machine.cfg = replace(machine.cfg, persistence_windows=1)
    windows, alerts = [], []
    for i, (s, e) in enumerate(bounds):
        falls, other = {}, {}
        for tid, kpts, boxes in zip(tracked["track_ids"], tracked["tracks"], tracked["boxes"]):
            if all(b is None for b in boxes[s:e]):
                continue
            res = evaluate_track_pose(np.asarray(kpts)[s:e], fps=fps, config=pose_cfg)
            if fall_model is None:
                if res.fall.state == "yes":
                    falls[tid] = res.fall.score
            else:  # learned classifier; it replaced the threshold rule after the CAUCAFall evaluation
                feats = track_features(np.asarray(kpts)[s:e], fps, pose_cfg)
                if feats is not None:
                    prob = float(fall_model["model"].predict_proba(feats[None])[0, 1])
                    if prob >= fall_model["threshold"]:
                        falls[tid] = prob
            fired = [r for r in ("crouch", "hands_over_face", "aggressive_motion")
                     if getattr(res, r).state == "yes"]
            if fired:
                other[tid] = fired
        v_score, attn = violence(i) if violence else (None, None)
        fall_score = max(falls.values(), default=0.0)
        p, used = max(fall_score, v_score or 0.0), "max_rule"
        if fusion is not None and extras is not None and v_score is not None:
            pretrained, motion = extras(i)
            people = max((sum(b[f] is not None for b in tracked["boxes"]) for f in range(s, e)), default=0)
            p = float(fusion.predict_proba(np.array([[v_score, pretrained, fall_score, motion, people]]))[0])
            used = getattr(fusion, "name", "fusion")
        t = e / fps
        step = machine.update(timestamp_s=t, p_abnormal=p, fall_fired=bool(falls))
        if falls:
            category, who = "fall", max(falls, key=falls.get)
            why = f"fall detected for ID {who} (score {fall_score:.2f})"
            attribution = {"attribution_label": "heuristic attribution", "track_ids": [who]}
        else:
            category = "violence"
            present = {tid: _boxes_array(b, s, e) for tid, b in zip(tracked["track_ids"], tracked["boxes"])
                       if any(x is not None for x in b[s:e])}
            attribution = attribute_violence_event(present)
            who = attribution["track_id"]
            why = "violence score unavailable" if v_score is None else f"violence score {v_score:.2f}"
        if used != "max_rule" and not falls:
            why = f"violence score {pretrained:.2f} (fine-tuned VideoMAE)" if used == "videomae_or_fall" \
                else f"fused score {p:.2f}"
        window = {"index": i, "start_frame": s, "end_frame": e, "p_abnormal": p, "violence_score": v_score,
                  "scored_by": used,
                  "fall_score": fall_score, "other_rules": other, "level": step.level, "why": why,
                  "category": category if step.level != "Normal" else None, "track_id": who,
                  "attention_peak_frame": None if attn is None else
                  int(s + np.linspace(0, e - s - 1, len(attn)).round()[int(np.argmax(attn))])}
        windows.append(window)
        if step.emit_alert:
            scores = {"fall": fall_score} | ({} if v_score is None else {"violence": v_score})
            alerts.append(build_alert_record(
                category=category, level=step.level, track_id=who, expert_scores=scores,
                rule_fired=why, timestamp=f"video+{t:.2f}s", attribution=attribution))
    return {"fps": fps, "num_frames": n, "windows": windows, "alerts": alerts,
            "violence_scorer": violence is not None}

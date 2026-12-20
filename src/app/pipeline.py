"""Video -> tracks -> windows -> scores -> alerts.

P(abnormal) comes from the logistic-regression fusion when the model and both violence scores are
available, else from the larger of the own violence score and the fall score. A detected fall is
always Critical. Held distress postures (lying, hands over face,
raising hands; see distress.HOLD_SECONDS) raise Potential on their own.
A missing violence scorer is recorded as null, never as 0.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Mapping

import numpy as np

from src.actions.alert_record import build_alert_record
from src.experts.distress import distress_cues
from src.features.windows import window_bounds
from src.fusion.alerts import AlertStateMachine
from src.fusion.arbitration import ArbitrationConfig, arbitrate
from src.fusion.attribution import attribute_violence_event
from src.frontend.relink import later_ids, successors
from src.person.fall_classifier import track_features
from src.person.pose_rules import evaluate_track_pose, load_pose_rules_config

# (window index) -> (violence score, mean attention or None)
ViolenceFn = Callable[[int], "tuple[float, np.ndarray | None]"]


def _boxes_array(boxes: list, start: int, end: int) -> np.ndarray:
    return np.array([b if b is not None else [np.nan] * 4 for b in boxes[start:end]], dtype=float)


def analyse(tracked: Mapping[str, Any], violence: ViolenceFn | None = None,
            pose_cfg: Mapping[str, Any] | None = None, alert_cfg: Any = None,
            extras: Callable[[int], "tuple[float, float]"] | None = None, fusion: Any = None,
            fall_model: Mapping[str, Any] | None = None, suspicious: Any = None,
            arbitration: ArbitrationConfig | None = None) -> dict[str, Any]:
    """Score every window of a `track_video` result and run the alert state machine."""
    fps, n = float(tracked["fps"]), int(tracked["num_frames"])
    pose_cfg = pose_cfg or load_pose_rules_config()
    machine = AlertStateMachine(alert_cfg)
    bounds = window_bounds(n, fps)
    if len(bounds) == 1:  # a single window cannot show persistence, so it decides on its own
        machine.cfg = replace(machine.cfg, persistence_windows=1)
    windows, alerts = [], []
    reported: set[tuple[str, str]] = set()  # (posture, track) already alerted
    for i, (s, e) in enumerate(bounds):
        falls, other, postures = {}, {}, {}
        for tid, kpts, boxes in zip(tracked["track_ids"], tracked["tracks"], tracked["boxes"]):
            if all(b is None for b in boxes[s:e]):
                continue
            res = evaluate_track_pose(np.asarray(kpts)[s:e], fps=fps, config=pose_cfg)
            if fall_model is None:
                if res.fall.state == "yes":
                    falls[tid] = res.fall.score
            else:  # learned classifier; it replaced the threshold rule after the CAUCAFall evaluation
                if hasattr(fall_model["model"], "window_score"):  # forest + 1D-CNN ensemble
                    prob = fall_model["model"].window_score(np.asarray(kpts)[s:e], fps, pose_cfg)
                else:
                    feats = track_features(np.asarray(kpts)[s:e], fps, pose_cfg)
                    prob = None if feats is None else float(fall_model["model"].predict_proba(feats[None])[0, 1])
                if prob is not None and prob >= fall_model["threshold"]:
                    falls[tid] = prob
            cues = distress_cues(np.asarray(kpts)[s:e], fps, pose_cfg)
            if cues:
                postures[tid] = cues
            fired = [r for r in ("aggressive_motion",) if getattr(res, r).state == "yes"]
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
            # choose among people the tracker held: a third of the window, else the three longest seen
            seen = sorted(present, key=lambda t_: -np.isfinite(present[t_][:, 0]).sum())
            held = [t_ for t_ in seen if np.isfinite(present[t_][:, 0]).mean() >= 1 / 3]
            present = {t_: present[t_] for t_ in (held or seen[:3])}
            attribution = attribute_violence_event(present)
            who = attribution["track_id"]
            why = "violence score unavailable" if v_score is None else f"violence score {v_score:.2f}" + (
                f" ({violence.name})" if hasattr(violence, "name") else "")
        if used != "max_rule" and not falls:
            why = f"violence score {pretrained:.2f} (fine-tuned VideoMAE)" if used == "videomae_or_fall" \
                else f"fused score {p:.2f}"
        level = step.level
        module = "Distress" if falls else "Violence"
        cue = "fall" if falls else ""
        if postures and not falls and level == "Normal":  # posture alone: Potential Distress
            who = next(iter(postures))
            cue = postures[who][0]
            level, module, category = "Potential", "Distress", cue
            why = f"{cue} held by ID {who}"
            attribution = {"attribution_label": "person whose posture fired", "track_ids": [who]}
        window = {"index": i, "start_frame": s, "end_frame": e, "p_abnormal": p, "violence_score": v_score,
                  "scored_by": used,
                  "fall_score": fall_score, "other_rules": other, "postures": postures, "level": level, "why": why,
                  "module": module if level != "Normal" else None,
                  "category": category if level != "Normal" else None, "track_id": who,
                  "attention_peak_frame": None if attn is None else
                  int(s + np.linspace(0, e - s - 1, len(attn)).round()[int(np.argmax(attn))])}
        windows.append(window)
        if suspicious is not None:  # paper 3: scored person by person, so no guessing who
            people = suspicious(s, e)
            window["suspicious_score"] = max((r["p"] for r in people.values()), default=0.0)  # for the chart only
            for tid, r in people.items():
                if r["p"] < suspicious.threshold or (r["class"], tid) in reported:
                    continue
                reported.add((r["class"], tid))
                if window["level"] == "Normal":
                    window.update(level="Potential", module="Suspicious activity", category=r["class"],
                                  track_id=tid, why=f"suspicious behaviour by ID {tid}")
                record = build_alert_record(
                    category=r["class"], level="Potential", track_id=tid, expert_scores={"suspicious": r["p"]},
                    rule_fired=f"suspicious behaviour by ID {tid} (score {r['p']:.2f}, closest class {r['class'].lower()})",
                    timestamp=f"video+{t:.2f}s",
                    attribution={"attribution_label": "scored individually", "track_ids": [tid]})
                alerts.append(record | {"module": "Suspicious activity", "cue": "", "heat": r})
        posture_only = module == "Distress" and not falls and level != "Normal"
        if step.emit_alert or (posture_only and (cue, str(who)) not in reported):
            reported.add((cue, str(who)))
            scores = {"fall": fall_score} | ({} if v_score is None else {"violence": v_score})
            record = build_alert_record(
                category=category, level=level, track_id=who, expert_scores=scores,
                rule_fired=why, timestamp=f"video+{t:.2f}s", attribution=attribution)
            alerts.append(record | {"module": module, "cue": cue})
        # a fall must not hide violence in the same window: report that separately
        t1 = machine.cfg.t1_potential
        fighting = v_score is not None and v_score >= t1 and (
            machine.cfg.persistence_windows == 1 or (windows[-2:-1] and (windows[-2]["violence_score"] or 0) >= t1))
        if falls and fighting and not any(a["module"] == "Violence" for a in alerts):
            present = {tid: _boxes_array(b, s, e) for tid, b in zip(tracked["track_ids"], tracked["boxes"])
                       if any(x is not None for x in b[s:e])}
            pair = attribute_violence_event(present)
            record = build_alert_record(
                category="violence", level="Critical" if v_score >= machine.cfg.t2_critical else "Potential",
                track_id=pair["track_id"], expert_scores={"violence": v_score},
                rule_fired=f"violence score {v_score:.2f}" + (
                    f" ({violence.name})" if hasattr(violence, "name") else ""),
                timestamp=f"video+{t:.2f}s", attribution=pair)
            alerts.append(record | {"module": "Violence", "cue": ""})
    if arbitration is not None:  # optional cross-category rules (src/fusion/arbitration.py); only removes alerts
        alerts = arbitrate(alerts, windows, tracked, arbitration, machine.cfg.t2_critical)
    links = successors(tracked)  # same person, new ID (e.g. after a fall); reporting only, scores unchanged
    for a in alerts:
        later = {tid: later_ids(tid, links) for tid in str(a.get("track_id") or "").split(",") if tid and tid != "None"}
        if any(later.values()):
            a["later_track_ids"] = {k: v for k, v in later.items() if v}
    return {"fps": fps, "num_frames": n, "windows": windows, "alerts": alerts,
            "violence_scorer": violence is not None}

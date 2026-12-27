"""Video -> tracks -> windows -> scores -> alerts.

Violence, distress and suspicious activity keep separate alert states, so an alert in one category
never hides another. Violence is driven by the violence score (or the optional fused score), distress
by falls (always Critical) and held postures (lying, hands over face, raising hands; see
distress.HOLD_SECONDS), suspicious activity is one incident until it has been quiet for the cooldown.
A window shows its most serious state. A missing violence scorer is recorded as null, never as 0.

`WindowDecider` holds that state and decides one window at a time, so the file pipeline (`analyse`)
and the live engine (src/live/) run the same logic.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Mapping

import numpy as np

from src.actions.alert_record import build_alert_record
from src.experts.distress import HOLD_SECONDS, distress_cues, onset_frame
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


UNCERTAIN_FALL = 0.5  # a fall score from here up to the alert threshold is reported as uncertain


def _longest(tracked: Mapping[str, Any], s: int, e: int) -> str:
    """The track seen in most frames of the window; "?" when nobody was tracked."""
    seen = {t: sum(b is not None for b in boxes[s:e]) for t, boxes in zip(tracked["track_ids"], tracked["boxes"])}
    return max(seen, key=seen.get) if seen and max(seen.values()) else "?"


class WindowDecider:
    """Alert state across windows; `step` decides one window of tracked people."""

    def __init__(self, pose_cfg: Mapping[str, Any] | None = None, alert_cfg: Any = None,
                 fall_model: Mapping[str, Any] | None = None, fusion: Any = None,
                 single_window: bool = False, holds: Mapping[str, float | None] = HOLD_SECONDS) -> None:
        self.pose_cfg = pose_cfg or load_pose_rules_config()
        self.holds = holds  # seconds each posture must last; the live app leaves most of them to src/person/signs.py
        self.fall_model, self.fusion = fall_model, fusion
        self.scene, self.distress = AlertStateMachine(alert_cfg), AlertStateMachine(alert_cfg)  # violence; falls
        if single_window:  # a single window cannot show persistence, so it decides on its own
            self.scene.cfg = replace(self.scene.cfg, persistence_windows=1)
        self.reported: dict[tuple[str, str], float] = {}  # (posture, track) -> when last seen
        self.suspicious_active: float | None = None  # end time of the last window with suspicious behaviour
        self.fall_active: float | None = None  # end time of the last window with a fall
        self.heat: Mapping[str, Any] | None = None  # per-person heatmaps of the last suspicious window

    def step(self, i: int, tracked: Mapping[str, Any], s: int, e: int, t: float, v_score: float | None,
             attn: "np.ndarray | None" = None, violence_name: str | None = None,
             people: "Mapping[str, Mapping[str, Any]] | None" = None, suspicious_threshold: float = 1.0,
             extras: "tuple[float, float] | None" = None,
             fall_video: "tuple[float, float] | None" = None) -> "tuple[dict[str, Any], list[dict[str, Any]]]":
        """(window record, new alerts) for frames [s, e) of `tracked`, a window that ends at `t` seconds."""
        fps, pose_cfg, fall_model, fusion = float(tracked["fps"]), self.pose_cfg, self.fall_model, self.fusion
        scene, distress, alerts = self.scene, self.distress, []
        falls, other, postures = {}, {}, {}
        unclear: dict[str, float] = {}  # not sure enough to alert (rule S4-U)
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
                elif prob is not None and prob >= UNCERTAIN_FALL:
                    unclear[tid] = prob
            cues = distress_cues(np.asarray(kpts)[s:e], fps, pose_cfg, self.holds)
            if cues:
                postures[tid] = cues
            fired = [r for r in ("aggressive_motion",) if getattr(res, r).state == "yes"]
            if fired:
                other[tid] = fired
        if fall_video is not None:  # video model: it judges the window, the classifier only says who
            prob, threshold = fall_video
            who = max(falls, key=falls.get) if falls else _longest(tracked, s, e)
            falls = {who: prob} if prob >= threshold else {}
            unclear = {who: prob} if UNCERTAIN_FALL <= prob < threshold else {}
        fall_score = max(falls.values(), default=0.0)
        p, used = max(fall_score, v_score or 0.0), "max_rule"
        if fusion is not None and extras is not None and v_score is not None:
            pretrained, motion = extras
            people = max((sum(b[f] is not None for b in tracked["boxes"]) for f in range(s, e)), default=0)
            p = float(fusion.predict_proba(np.array([[v_score, pretrained, fall_score, motion, people]]))[0])
            used = getattr(fusion, "name", "fusion")
        def onset(who: str, cue: str) -> int:
            """Frame where this distress event starts; the window's last frame when the keypoints do not say."""
            if who not in tracked["track_ids"]:  # a fall seen in the picture with nobody tracked
                return e - 1
            kpts = np.asarray(tracked["tracks"][tracked["track_ids"].index(who)])[s:e]
            at = onset_frame(kpts, fps, pose_cfg, cue)
            return e - 1 if at is None else s + at

        # violence: its own state, so a fall in the same window neither hides it nor feeds it
        scene_p = p if used != "max_rule" else (v_score or 0.0)
        v_step = scene.update(timestamp_s=t, p_abnormal=scene_p)
        d_step = distress.update(timestamp_s=t, p_abnormal=fall_score, fall_fired=bool(falls))

        present = {tid: _boxes_array(b, s, e) for tid, b in zip(tracked["track_ids"], tracked["boxes"])
                   if any(x is not None for x in b[s:e])}
        # choose among people the tracker held: a third of the window, else the three longest seen
        seen = sorted(present, key=lambda t_: -np.isfinite(present[t_][:, 0]).sum())
        held = [t_ for t_ in seen if np.isfinite(present[t_][:, 0]).mean() >= 1 / 3]
        attribution = attribute_violence_event({t_: present[t_] for t_ in (held or seen[:3])})
        why = "violence score unavailable" if v_score is None else f"violence score {v_score:.2f}" + (
            f" ({violence_name})" if violence_name else "")
        if used != "max_rule":
            why = f"violence score {pretrained:.2f} (fine-tuned VideoMAE)" if used == "videomae_or_fall" \
                else f"fused score {p:.2f}"
        calm = v_step.level == "Normal"
        base = {"level": v_step.level, "why": why, "track_id": attribution["track_id"],
                "module": None if calm else "Violence", "category": None if calm else "violence"}

        # distress: a fall, else a held posture
        fall_who = max(falls, key=falls.get) if falls else None
        posture_who = next(iter(postures)) if postures and not falls else None
        event = None  # what the window shows instead of `base` once the distress event has started
        if fall_who is not None:
            event = {"level": d_step.level, "module": "Distress", "category": "fall", "track_id": fall_who,
                     "why": f"fall detected for ID {fall_who} (score {fall_score:.2f})",
                     "event_frame": onset(fall_who, "fall")}
        elif posture_who is not None and calm:
            cue = postures[posture_who][0]
            event = {"level": "Potential", "module": "Distress", "category": cue, "track_id": posture_who,
                     "why": f"{cue} held by ID {posture_who}", "event_frame": onset(posture_who, cue)}
        window = {"index": i, "start_frame": s, "end_frame": e, "p_abnormal": p, "violence_score": v_score,
                  "scored_by": used, "fall_score": fall_score, "other_rules": other, "postures": postures,
                  **base, "event_frame": None,
                  "attention_peak_frame": None if attn is None else
                  int(s + np.linspace(0, e - s - 1, len(attn)).round()[int(np.argmax(attn))])}
        if event is not None:
            window.update(event, before=base)

        # each module's own view of this window (the live engine builds incidents from these)
        first_cue = None if posture_who is None else postures[posture_who][0]
        window["modules"] = {
            "violence": {"level": v_step.level, "category": "violence", "score": v_score, "reason": why,
                         "person": attribution["track_id"], "attribution": attribution["attribution_label"],
                         "event_s": t - (e - s) / fps if fps else t},
            "distress": {"level": "Normal", "category": None},
            "suspicious": {"level": "Normal", "category": None}}
        if fall_who is not None:
            window["modules"]["distress"] = {
                "level": "Critical", "category": "fall", "score": float(fall_score), "person": fall_who,
                "reason": event["why"], "attribution": "heuristic attribution",
                "event_s": t - (e - event["event_frame"]) / fps}
        elif first_cue is not None:
            window["modules"]["distress"] = {
                "level": "Potential", "category": first_cue, "score": None, "person": posture_who,
                "reason": f"{first_cue} held by ID {posture_who}", "attribution": "person whose posture fired",
                "event_s": t - (e - onset(posture_who, first_cue)) / fps}
        elif unclear:  # a silent Watch entry: it never sounds and is never sent
            who = max(unclear, key=unclear.get)
            window["modules"]["distress"] = {
                "level": "Watch", "category": "fall", "score": float(unclear[who]), "person": who,
                "reason": f"possible fall, uncertain (score {unclear[who]:.2f}) for ID {who}",
                "attribution": "heuristic attribution", "event_s": t}
        if people is not None:  # paper 3: scored person by person, so no guessing who
            window["suspicious_score"] = max((r["p"] for r in people.values()), default=0.0)  # for the chart only
            hot = {tid: r for tid, r in people.items() if r["p"] >= suspicious_threshold}
            if hot:  # one incident however many tracker IDs it passes through
                best = max(hot, key=lambda k: hot[k]["p"])
                self.heat = hot[best]
                whole = hot[best].get("whole_view", False)  # the optional scene model sees no one in particular
                if whole:
                    self.heat = None
                window["modules"]["suspicious"] = {
                    "level": "Potential", "category": hot[best]["class"], "score": float(hot[best]["p"]),
                    "person": None if whole else best, "event_s": t - (e - s) / fps if fps else t,
                    "attribution": "whole view, no person named" if whole else "scored individually",
                    "reason": f"suspicious activity in view (scene score {hot[best]['p']:.2f})" if whole else
                              f"suspicious behaviour by ID {best} (score {hot[best]['p']:.2f}, "
                              f"closest class {hot[best]['class'].lower()})"}
                new = self.suspicious_active is None or t - self.suspicious_active >= scene.cfg.cooldown_seconds
                self.suspicious_active = t
                if new:
                    r = hot[best]
                    tid = None if whole else best
                    who = "in view" if whole else f"by ID {tid}"
                    if window["level"] == "Normal":
                        window.update(level="Potential", module="Suspicious activity", category=r["class"],
                                      track_id=tid, why=window["modules"]["suspicious"]["reason"] if whole else
                                      f"suspicious behaviour {who}")
                    record = build_alert_record(
                        category=r["class"], level="Potential", track_id=tid, expert_scores={"suspicious": r["p"]},
                        rule_fired=window["modules"]["suspicious"]["reason"], timestamp=f"video+{t:.2f}s",
                        attribution={"attribution_label": window["modules"]["suspicious"]["attribution"],
                                     "track_ids": [] if whole else [tid]})
                    alerts.append(record | {"module": "Suspicious activity", "cue": "", "heat": None if whole else r})

        scores = {} if v_score is None else {"violence": v_score}
        if d_step.emit_alert and fall_who is not None:
            record = build_alert_record(
                category="fall", level=d_step.level, track_id=fall_who, expert_scores={"fall": fall_score} | scores,
                rule_fired=event["why"], timestamp=f"video+{t:.2f}s",
                attribution={"attribution_label": "heuristic attribution", "track_ids": [fall_who]})
            alerts.append(record | {"module": "Distress", "cue": "fall", "event_frame": event["event_frame"],
                                    "event_s": round(t - (e - event["event_frame"]) / fps, 2)})
        if fall_who is not None:
            self.fall_active = t
        after_fall = self.fall_active is not None and t - self.fall_active < distress.cfg.cooldown_seconds
        # lying down just after a fall is the same event, even if the tracker has given the person a new ID
        cue = next((c for c in postures.get(posture_who, ()) if not (after_fall and c == "lying down")), None)
        fresh = False
        if cue is not None:
            last = self.reported.get((cue, str(posture_who)))
            fresh = last is None or t - last >= distress.cfg.cooldown_seconds
            self.reported[(cue, str(posture_who))] = t
        if fresh:
            at = onset(posture_who, cue)
            record = build_alert_record(
                category=cue, level="Potential", track_id=posture_who, expert_scores={"fall": fall_score} | scores,
                rule_fired=f"{cue} held by ID {posture_who}", timestamp=f"video+{t:.2f}s",
                attribution={"attribution_label": "person whose posture fired", "track_ids": [posture_who]})
            alerts.append(record | {"module": "Distress", "cue": cue, "event_frame": at, "event_s": round(t - (e - at) / fps, 2)})
        if v_step.emit_alert:
            record = build_alert_record(
                category="violence", level=v_step.level, track_id=attribution["track_id"],
                expert_scores={"fall": fall_score} | scores, rule_fired=why, timestamp=f"video+{t:.2f}s",
                attribution=attribution)
            alerts.append(record | {"module": "Violence", "cue": ""})
        self.previous = window
        return window, alerts


def analyse(tracked: Mapping[str, Any], violence: ViolenceFn | None = None,
            pose_cfg: Mapping[str, Any] | None = None, alert_cfg: Any = None,
            extras: Callable[[int], "tuple[float, float]"] | None = None, fusion: Any = None,
            fall_model: Mapping[str, Any] | None = None, suspicious: Any = None,
            arbitration: ArbitrationConfig | None = None,
            fall_video: "Callable[[int, int], tuple[float, float]] | None" = None,
            holds: Mapping[str, float | None] = HOLD_SECONDS) -> dict[str, Any]:
    """Score every window of a `track_video` result and run the alert state machine.

    `fall_video(start, end)` gives (score, threshold) of the video fall model, which then decides instead of `fall_model`."""
    fps, n = float(tracked["fps"]), int(tracked["num_frames"])
    bounds = window_bounds(n, fps)
    decider = WindowDecider(pose_cfg, alert_cfg, fall_model, fusion, single_window=len(bounds) == 1, holds=holds)
    windows, alerts = [], []
    for i, (s, e) in enumerate(bounds):
        v_score, attn = violence(i) if violence else (None, None)
        window, new = decider.step(
            i, tracked, s, e, e / fps, v_score, attn, getattr(violence, "name", None),
            people=None if suspicious is None else suspicious(s, e),
            suspicious_threshold=1.0 if suspicious is None else suspicious.threshold,
            extras=extras(i) if fusion is not None and extras is not None and v_score is not None else None,
            fall_video=None if fall_video is None else fall_video(s, e))
        windows.append(window)
        alerts.extend(new)
    if arbitration is not None:  # optional cross-category rules (src/fusion/arbitration.py); only removes alerts
        alerts = arbitrate(alerts, windows, tracked, arbitration, decider.scene.cfg.t2_critical)
    links = successors(tracked)  # same person, new ID (e.g. after a fall); reporting only, scores unchanged
    for a in alerts:
        later = {tid: later_ids(tid, links) for tid in str(a.get("track_id") or "").split(",") if tid and tid != "None"}
        if any(later.values()):
            a["later_track_ids"] = {k: v for k, v in later.items() if v}
    return {"fps": fps, "num_frames": n, "windows": windows, "alerts": alerts,
            "violence_scorer": violence is not None}

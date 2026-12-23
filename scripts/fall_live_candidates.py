"""Stage 6: can a fall classifier that has seen real surveillance footage replace the live one?

RULE, committed before any result of this script:

* Pose model: yolov8n-pose, as in live mode.
* A window of a track is judged only if the person can be seen well enough (`usable`): present in at least half of
  the frames, a median of 9 or more visible joints, at least 64 px tall. Otherwise it is "unknown", not a fall.
* Candidates: {base, rich} features x {random forest, extra trees, gradient boosting} x {with, without the
  confirmation over time (upright, then a fast drop, then low)}.
* Training: UR Fall, GMDCSA24 and Le2i clips, plus windows of normal footage from MEVA cameras G419 and G421 as
  negatives. CAUCAFall is never trained on.
* Threshold of a candidate: the higher of (a) just above its highest score on MEVA camera G420 (tuning: no alarm
  there) and (b) the score that 10% of the normal training clips reach out of fold.
* Choice: highest out-of-fold recall on the UR Fall / GMDCSA24 / Le2i fall clips (folds grouped by subject) at that
  threshold; ties go to the earlier candidate.
* Go live only if the chosen candidate (1) catches more CAUCAFall falls than the live model, (2) with at most 10%
  false alarms on CAUCAFall normal clips, and (3) raises no fall incident on the held-out MEVA cameras G423 and
  G330 (0.25 h, so "at most 1 an hour" means none). Otherwise the live model stays.

CAUCAFall and MEVA have both been used by earlier experiments, so neither is untouched data.

    python scripts/fall_live_candidates.py --out outputs/experiments/2026-12-24_fall_live_candidates/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "overnight"))
from falls import MODELS, load  # noqa: E402  the same clips and classifiers as the overnight comparison
from src.features.windows import window_bounds  # noqa: E402
from src.person.fall_classifier import clip_features, load_fall_model, track_features  # noqa: E402
from src.person.fall_quality import confirmed_over_time, usable  # noqa: E402
from src.person.fall_rich import rich_features  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

FEATS = {"base": track_features, "rich": rich_features}
NAMES = ("rf", "extra", "gb")
MEVA = Path("cache/alarms/meva")
CAMERAS = {"train": ("G419", "G421"), "tune": ("G420",), "heldout": ("G423", "G330")}
LIVE_MODEL, LIVE_THRESHOLD = "cache/demo_models/fall_classifier.joblib", 0.649966
MERGE_S = 30.0


def windows_of(tracks: list, fps: float, frames: int, cfg: Mapping[str, Any], gate: bool) -> list[dict]:
    """Every (track, window) that may be judged: its features, its end time and whether a fall is confirmed."""
    out = []
    for track in tracks:
        k = np.asarray(track, dtype=np.float64)
        for start, end in window_bounds(frames, fps):
            w = k[start:end]
            if gate and not usable(w, cfg["conf_min"]):
                continue
            base = track_features(w, fps, cfg)
            if base is None:
                continue
            out.append({"end_s": end / fps, "base": base, "rich": np.nan_to_num(rich_features(w, fps, cfg)),
                        "confirmed": confirmed_over_time(w, fps, cfg["conf_min"])})
    return out


def probabilities(model: Any, windows: list[dict], kind: str, confirm: bool) -> np.ndarray:
    if not windows:
        return np.zeros(0)
    p = model.predict_proba(np.stack([w[kind] for w in windows]))[:, 1]
    if confirm:
        p = np.where([w["confirmed"] for w in windows], p, 0.0)
    return p


def incidents(windows: list[dict], p: np.ndarray, threshold: float) -> int:
    """Alarms as live mode counts them: flagged windows closer than 30 s are one incident."""
    last, count = None, 0
    for end in sorted(w["end_s"] for w, v in zip(windows, p) if v >= threshold):
        count += last is None or end - last >= MERGE_S
        last = end
    return int(count)


def meva(role: str, cfg: Mapping[str, Any], gate: bool) -> tuple[list[list[dict]], float]:
    """(windows of each video, hours) for the cameras of one role."""
    videos, seconds = [], 0.0
    for f in sorted(MEVA.glob("*.json")):
        if not any(c in f.name for c in CAMERAS[role]):
            continue
        clip = json.loads(f.read_text())
        seconds += clip["num_frames"] / clip["fps"]
        videos.append(windows_of(clip["tracks"], clip["fps"], clip["num_frames"], cfg, gate))
    return videos, seconds / 3600


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="cache/fall/fall_classifier_stage6.joblib")
    a = ap.parse_args()
    cfg = load_pose_rules_config()
    clips = load("v8n")
    cauca = [i for i, c in enumerate(clips) if c["set"] == "cauca"]
    dev = [i for i, c in enumerate(clips) if c["set"] != "cauca"]
    y = np.array([c["label"] for c in clips])
    groups = np.array([c["group"] for c in clips])
    judged = [windows_of(c["tracks"], c["fps"], len(c["tracks"][0]) if c["tracks"] else 0, cfg, True) for c in clips]
    train_meva, train_hours = meva("train", cfg, True)
    tune, tune_hours = meva("tune", cfg, True)
    negatives = [w for video in train_meva for w in video]
    tune_windows = [w for video in tune for w in video]
    print(f"{len(dev)} development clips, {len(cauca)} CAUCAFall, {len(negatives)} MEVA negative windows, "
          f"{len(tune_windows)} tuning windows", flush=True)

    def fit(name: str, kind: str, idx: list[int]):
        """Whole-clip features of each clip (as the live model was trained) plus the MEVA negative windows."""
        X, t = [], []
        for i in idx:
            feats = clip_features(clips[i], cfg)
            if not feats:
                continue
            if kind == "rich":
                longest = max(clips[i]["tracks"], key=lambda tr: (np.asarray(tr)[..., 2] >= cfg["conf_min"]).sum())
                row = rich_features(np.asarray(longest), clips[i]["fps"], cfg)
                if row is None:
                    continue
                X.append(np.nan_to_num(row))
            else:
                X.append(feats[0])
            t.append(y[i])
        X += [w[kind] for w in negatives]
        t += [0] * len(negatives)
        return MODELS[name]().fit(np.stack(X), np.array(t))

    def clip_scores(model, kind: str, confirm: bool, idx: list[int]) -> np.ndarray:
        return np.array([probabilities(model, judged[i], kind, confirm).max(initial=0.0) for i in idx])

    table = []
    for kind in FEATS:
        for name in NAMES:
            oof = {False: np.zeros(len(clips)), True: np.zeros(len(clips))}
            for train_i, test_i in GroupKFold(5).split(dev, groups=groups[dev]):
                model = fit(name, kind, [dev[i] for i in train_i])
                test = [dev[i] for i in test_i]
                for confirm in oof:
                    oof[confirm][test] = clip_scores(model, kind, confirm, test)
            final = fit(name, kind, dev)
            for confirm in (False, True):
                s = oof[confirm]
                t_meva = float(np.nextafter(probabilities(final, tune_windows, kind, confirm).max(initial=0.0), 1.0))
                normal = np.sort(s[[i for i in dev if y[i] == 0]])
                t_clips = float(np.nextafter(normal[int(np.ceil(0.9 * len(normal))) - 1], 1.0))
                threshold = max(t_meva, t_clips)
                falls = [i for i in dev if y[i] == 1]
                table.append({"features": kind, "model": name, "confirm": confirm, "threshold": threshold,
                              "threshold_from": "MEVA tuning" if t_meva >= t_clips else "normal clips",
                              "oof_recall": float((s[falls] >= threshold).mean()), "fitted": final})
                print({k: v for k, v in table[-1].items() if k != "fitted"}, flush=True)
    best = max(table, key=lambda r: r["oof_recall"])

    def cauca_result(s: np.ndarray, threshold: float) -> dict:
        t = y[cauca]
        return {"recall": float((s[t == 1] >= threshold).mean()), "false_alarm_rate": float((s[t == 0] >= threshold).mean()),
                "falls": int((t == 1).sum()), "normals": int((t == 0).sum())}

    live = load_fall_model(LIVE_MODEL)
    live_cauca = np.array([probabilities(
        live["model"], windows_of(clips[i]["tracks"], clips[i]["fps"], len(clips[i]["tracks"][0]) if clips[i]["tracks"] else 0,
                                  cfg, False), "base", False).max(initial=0.0) for i in cauca])
    new_cauca = clip_scores(best["fitted"], best["features"], best["confirm"], cauca)

    held_new, hours = meva("heldout", cfg, True)
    held_live, _ = meva("heldout", cfg, False)  # the live model has no quality gate
    old_alarms = sum(incidents(v, probabilities(live["model"], v, "base", False), LIVE_THRESHOLD) for v in held_live)
    new_alarms = sum(incidents(v, probabilities(best["fitted"], v, best["features"], best["confirm"]), best["threshold"])
                     for v in held_new)
    old = {"cauca": cauca_result(live_cauca, LIVE_THRESHOLD), "heldout_incidents": old_alarms,
           "heldout_per_hour": round(old_alarms / hours, 2)}
    new = {"cauca": cauca_result(new_cauca, best["threshold"]), "heldout_incidents": new_alarms,
           "heldout_per_hour": round(new_alarms / hours, 2)}
    checks = {"catches_more_cauca_falls": new["cauca"]["recall"] > old["cauca"]["recall"],
              "cauca_false_alarms_at_most_10pct": new["cauca"]["false_alarm_rate"] <= 0.10,
              "no_heldout_incident": new_alarms == 0}
    result = {"data_source": "UR Fall, GMDCSA24, Le2i (development); CAUCAFall (check); MEVA by camera (normal footage)",
              "cameras": CAMERAS, "hours": {"train": train_hours, "tune": tune_hours, "heldout": hours},
              "candidates": [{k: v for k, v in r.items() if k != "fitted"} for r in table],
              "chosen": {k: v for k, v in best.items() if k != "fitted"}, "live": old, "new": new, "checks": checks,
              "decision": "replace the live model" if all(checks.values()) else "keep the live model"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    joblib.dump({"model": best["fitted"], "threshold": best["threshold"], "features": best["features"],
                 "confirm": best["confirm"]}, a.save)
    print(json.dumps({k: result[k] for k in ("chosen", "live", "new", "checks", "decision")}, indent=1))


if __name__ == "__main__":
    main()

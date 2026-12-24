"""Does SYNTHETIC training data make the fall classifier better on REAL footage?

Synthetic data was requested by Daya (24 Dec) because no new footage can be filmed. It is used for training only.

RULE, committed before any result of this script:

* Same real data, pose model, quality gate, threshold rule, MEVA camera split and go-live checks as
  `scripts/fall_live_candidates.py`. Confirmation over time is left out (it lowered recall in every pair there).
* Candidates: {base, rich} features x {random forest, extra trees, gradient boosting} x training data
  {real, real + augmented copies, real + stick figures, real + both}.
  Augmented copies: 2 per real training clip, made inside each fold from that fold's training clips only.
  Stick figures: 200 falls and 300 everyday movements (seed 42).
* Choice: highest out-of-fold recall on the REAL fall clips at the candidate's threshold; ties go to the earlier one.
* Go live only if the choice (1) catches more CAUCAFall falls than the live model, (2) with at most 10% false alarms
  on CAUCAFall normal clips, and (3) raises no incident on the held-out MEVA cameras. A pass is reported to Daya
  and saved under a new name; no config or weight file is changed by this script.

CAUCAFall and the held-out cameras were both used before (the cameras once, in stage 6), so neither is untouched.
FOLLOW-UP, written after the first run of this rule (results in 2026-12-24_fall_synthetic): that run showed that the
quality gate measured a person's size by vertical height, so it threw out people lying down (nothing judged in 77 of
159 Le2i fall clips). The gate now uses the longer side of the box. The rule above is otherwise unchanged and the
second run is written to a new folder. It was decided after seeing CAUCAFall results, so read it with that in mind.

The "synthetic_check" block scores fresh stick figures. It is a what-if probe and NOT an accuracy figure.

    python scripts/fall_synthetic.py --out outputs/experiments/2026-12-24_fall_synthetic/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "overnight"))
from fall_live_candidates import (FEATS, LIVE_MODEL, LIVE_THRESHOLD, incidents, meva, probabilities,  # noqa: E402
                                  windows_of)
from falls import MODELS, load  # noqa: E402
from src.person.fall_classifier import load_fall_model  # noqa: E402
from src.person.fall_synth import FALLS, NORMALS, augment, synthetic_clip  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

DATA = ("real", "real+aug", "real+synth", "real+both")
COPIES, N_FALL, N_NORMAL, SEED = 2, 200, 300, 42


def main_track(clip: dict, conf: float) -> np.ndarray | None:
    """The most visible track: the one the clip's label describes."""
    tracks = [np.asarray(t, dtype=np.float64) for t in clip["tracks"]]
    return max(tracks, key=lambda t: (t[..., 2] >= conf).sum()) if tracks else None


def row(track: np.ndarray, fps: float, kind: str, cfg: dict) -> np.ndarray | None:
    f = FEATS[kind](track, fps, cfg)
    return None if f is None else np.nan_to_num(f)


def stick_figures(n_fall: int, n_normal: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return ([synthetic_clip(FALLS[i % len(FALLS)], rng) for i in range(n_fall)]
            + [synthetic_clip(NORMALS[i % len(NORMALS)], rng) for i in range(n_normal)])


def windows(clip: dict, cfg: dict, gate: bool = True) -> list[dict]:
    frames = len(clip["tracks"][0]) if clip["tracks"] else 0
    return windows_of(clip["tracks"], clip["fps"], frames, cfg, gate)


def best_score(model, judged: list[dict], kind: str) -> float:
    return float(probabilities(model, judged, kind, False).max(initial=0.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save", default="cache/fall/fall_classifier_synth_gatefix.joblib")
    a = ap.parse_args()
    cfg = load_pose_rules_config()
    clips = load("v8n")
    y = np.array([c["label"] for c in clips])
    groups = np.array([c["group"] for c in clips])
    cauca = [i for i, c in enumerate(clips) if c["set"] == "cauca"]
    dev = [i for i, c in enumerate(clips) if c["set"] != "cauca"]
    falls = [i for i in dev if y[i] == 1]
    judged = [windows(c, cfg) for c in clips]
    negatives = [w for video in meva("train", cfg, True)[0] for w in video]
    tune = [w for video in meva("tune", cfg, True)[0] for w in video]
    synth = stick_figures(N_FALL, N_NORMAL, SEED)

    real_rows, aug_rows, synth_rows = ({k: {} for k in FEATS} for _ in range(3))
    for i in dev:
        track = main_track(clips[i], cfg["conf_min"])
        if track is None:
            continue
        rng = np.random.default_rng(SEED + i)
        copies = [augment(track, rng) for _ in range(COPIES)]
        for kind in FEATS:
            if (r := row(track, clips[i]["fps"], kind, cfg)) is not None:
                real_rows[kind][i] = r
            aug_rows[kind][i] = [r for c in copies if (r := row(c, clips[i]["fps"], kind, cfg)) is not None]
    for kind in FEATS:
        synth_rows[kind] = [(r, c["label"]) for c in synth if (r := row(c["tracks"][0], c["fps"], kind, cfg)) is not None]
    print(f"{len(dev)} real development clips, {len(cauca)} CAUCAFall, {len(synth)} stick figures, "
          f"{len(negatives)} MEVA negative windows", flush=True)

    def fit(name: str, kind: str, data: str, idx: list[int]):
        pairs = [(real_rows[kind][i], y[i]) for i in idx if i in real_rows[kind]]
        if data in ("real+aug", "real+both"):
            pairs += [(r, y[i]) for i in idx for r in aug_rows[kind].get(i, [])]
        if data in ("real+synth", "real+both"):
            pairs += synth_rows[kind]
        pairs += [(w[kind], 0) for w in negatives]
        model = MODELS[name]().fit(np.stack([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1  # many tiny predictions: one core is far faster and gives the same numbers
        return model

    table = []
    for data in DATA:
        for kind in FEATS:
            for name in ("rf", "extra", "gb"):
                oof = np.zeros(len(clips))
                for train_i, test_i in GroupKFold(5).split(dev, groups=groups[dev]):
                    model = fit(name, kind, data, [dev[i] for i in train_i])
                    for i in (dev[i] for i in test_i):
                        oof[i] = best_score(model, judged[i], kind)
                final = fit(name, kind, data, dev)
                t_meva = float(np.nextafter(best_score(final, tune, kind), 1.0))
                normal = np.sort(oof[[i for i in dev if y[i] == 0]])
                t_clips = float(np.nextafter(normal[int(np.ceil(0.9 * len(normal))) - 1], 1.0))
                threshold = max(t_meva, t_clips)
                table.append({"data": data, "features": kind, "model": name, "threshold": threshold,
                              "oof_recall": float((oof[falls] >= threshold).mean()),
                              "oof_auc": float(roc_auc_score(y[dev], oof[dev])), "fitted": final})
                print({k: v for k, v in table[-1].items() if k != "fitted"}, flush=True)
    best = max(table, key=lambda r: r["oof_recall"])

    live = load_fall_model(LIVE_MODEL)
    held_new, hours = meva("heldout", cfg, True)
    held_live, _ = meva("heldout", cfg, False)  # the live model has no quality gate
    probe = stick_figures(100, 140, SEED + 1)

    def report(model, threshold: float, kind: str, gate: bool) -> dict:
        s = np.array([best_score(model, judged[i] if gate else windows(clips[i], cfg, False), kind) for i in cauca])
        t = y[cauca]
        alarms = sum(incidents(v, probabilities(model, v, kind, False), threshold)
                     for v in (held_new if gate else held_live))
        p = np.array([best_score(model, windows(c, cfg, gate), kind) for c in probe])
        pl = np.array([c["label"] for c in probe])
        return {"threshold": threshold,
                "cauca": {"recall": float((s[t == 1] >= threshold).mean()), "auc": float(roc_auc_score(t, s)),
                          "false_alarm_rate": float((s[t == 0] >= threshold).mean()),
                          "falls": int((t == 1).sum()), "normals": int((t == 0).sum())},
                "heldout_incidents": alarms, "heldout_per_hour": round(alarms / hours, 2),
                "synthetic_check": {"recall": float((p[pl == 1] >= threshold).mean()),
                                    "false_alarm_rate": float((p[pl == 0] >= threshold).mean())}}

    old = report(live["model"], LIVE_THRESHOLD, "base", False)
    new = report(best["fitted"], best["threshold"], best["features"], True)
    by_data = {}  # exploratory: the best candidate of each kind of training data, never used to choose
    for data in DATA:
        r = max((x for x in table if x["data"] == data), key=lambda x: x["oof_recall"])
        by_data[data] = {"features": r["features"], "model": r["model"], "oof_recall": r["oof_recall"],
                         **report(r["fitted"], r["threshold"], r["features"], True)}
    checks = {"catches_more_cauca_falls": new["cauca"]["recall"] > old["cauca"]["recall"],
              "cauca_false_alarms_at_most_10pct": new["cauca"]["false_alarm_rate"] <= 0.10,
              "no_heldout_incident": new["heldout_incidents"] == 0}
    result = {"data_source": "Real: UR Fall, GMDCSA24, Le2i (development), CAUCAFall (check), MEVA by camera. "
                             "Synthetic (training only): src/person/fall_synth.py, seed 42",
              "candidates": [{k: v for k, v in r.items() if k != "fitted"} for r in table],
              "chosen": {k: v for k, v in best.items() if k != "fitted"}, "live": old, "new": new,
              "best_by_training_data_exploratory": by_data, "heldout_hours": hours, "checks": checks,
              "decision": "passes: offer to Daya" if all(checks.values()) else "keep the live model"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    joblib.dump({"model": best["fitted"], "threshold": best["threshold"], "features": best["features"],
                 "confirm": False}, a.save)
    print(json.dumps({k: result[k] for k in ("chosen", "live", "new", "best_by_training_data_exploratory",
                                             "checks", "decision")}, indent=1))


if __name__ == "__main__":
    main()

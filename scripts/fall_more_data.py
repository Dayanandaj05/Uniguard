"""Does adding Le2i fall scenes make the fall classifier better? Decided by a rule fixed before any result.

Models: A = the live classifier (random forest, trained on UR Fall + GMDCSA24) at its strict 5%-budget threshold;
B = the same recipe trained on those clips plus Le2i (four scenes: coffee room, home, lecture room, office).
B's threshold is the lowest one letting through at most 5% of the non-fall clips in its own leave-one-group-out
predictions (the usual false-alarm budget rule). Nothing is tuned on any test clip.
Test 1: leave one Le2i scene out (B trained on the old clips plus the other three scenes; A is not trained on Le2i).
Test 2: CAUCAFall (100 clips), trained on nobody. B here is trained on the old clips plus all four scenes.
ADOPT B only if ALL hold:
  (a) mean of recall(Test 1, pooled over the four scenes) and recall(Test 2) is at least 10 points above A's;
  (b) B's AUC on CAUCAFall is not more than 0.02 below A's;
  (c) B's false-alarm rate is at most 10% on both tests.
Writes outputs/results/fall_more_data.json; --write_model also saves cache/fall/fall_classifier_le2i.joblib (never
over the live file; adopting is a separate, explicit step).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for
from src.person.fall_classifier import clip_features, clip_score
from src.person.pose_rules import load_pose_rules_config

OLD = ("cache/distress_keypoints/fall_tuning", "cache/distress_keypoints/heldout/falls")
LE2I, CAUCA = "cache/distress_keypoints/le2i", "cache/distress_keypoints/cauca"
BUDGET = 0.05


def make():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42)


def load(folders) -> list[dict]:
    return [json.loads(f.read_text()) for d in folders for f in sorted(Path(d).glob("*.json"))]


def fit(clips, feats, idx):
    use = [i for i in idx if feats[i]]
    return make().fit(np.stack([feats[i][0] for i in use]), np.array([clips[i]["label"] for i in use]))


def oof_threshold(clips, feats, groups, cfg, idx, budget=BUDGET) -> float:
    """Threshold at `budget` false alarms from leave-one-group-out scores on the clips `idx`."""
    idx = np.array(idx)
    scores = np.zeros(len(idx))
    for g in np.unique(groups[idx]):
        held = idx[groups[idx] == g]
        model = fit(clips, feats, [i for i in idx if groups[i] != g])
        for i in held:
            scores[np.where(idx == i)[0][0]] = clip_score(model, clips[i], cfg)
    neg = np.array([clips[i]["label"] == 0 for i in idx])
    return threshold_for(scores[neg], budget)


def rates(y: np.ndarray, s: np.ndarray, t: float) -> dict[str, float]:
    return {"recall": float((s[y == 1] >= t).mean()), "false_alarm_rate": float((s[y == 0] >= t).mean()),
            "auc": float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan"), "n": int(len(y)), "threshold": float(t)}


def decide(a: dict, b: dict) -> tuple[bool, dict[str, bool]]:
    mean = lambda d: (d["le2i_pooled"]["recall"] + d["cauca"]["recall"]) / 2
    checks = {"recall_mean_up_10pts": mean(b) - mean(a) >= 0.10,
              "cauca_auc_not_down_more_than_0.02": b["cauca"]["auc"] >= a["cauca"]["auc"] - 0.02,
              "false_alarms_at_most_10pct": b["le2i_pooled"]["false_alarm_rate"] <= 0.10 and b["cauca"]["false_alarm_rate"] <= 0.10}
    return all(checks.values()), checks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write_model", action="store_true")
    a = ap.parse_args()
    cfg = load_pose_rules_config()
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        subject = {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}
    old, le2i, cauca = load(OLD), load([LE2I]), load([CAUCA])
    clips = old + le2i
    groups = np.array([subject[c["path"]] for c in old] + [f"le2i_{c['subject']}" for c in le2i])
    feats = [clip_features(c, cfg) for c in clips]
    y_all = np.array([c["label"] for c in clips])
    n_old = len(old)
    live = joblib.load("cache/fall/fall_classifier.joblib")["model"]
    strict = json.loads(Path("configs/alert_presets.json").read_text())["strict"]["fall"]
    yc = np.array([c["label"] for c in cauca])

    # Test 1: leave one Le2i scene out
    scenes = sorted({c["subject"] for c in le2i})
    pooled = {"A": ([], []), "B": ([], [])}
    per_scene, thresholds = {}, {}
    for scene in scenes:
        test = [n_old + i for i, c in enumerate(le2i) if c["subject"] == scene]
        train = [i for i in range(len(clips)) if i not in test]
        t = oof_threshold(clips, feats, groups, cfg, train)
        model = fit(clips, feats, train)
        ys = y_all[test]
        sa = np.array([clip_score(live, clips[i], cfg) for i in test])
        sb = np.array([clip_score(model, clips[i], cfg) for i in test])
        per_scene[scene] = {"A": rates(ys, sa, strict), "B": rates(ys, sb, t)}
        for name, s in (("A", sa), ("B", sb)):
            pooled[name][0].append(ys)
            pooled[name][1].append(s)
        thresholds[scene] = t
        print(scene, json.dumps({k: {m: round(v, 3) for m, v in r.items()} for k, r in per_scene[scene].items()}), flush=True)
    # pooled recall/FA with each fold's own threshold for B
    def pooled_rates(name: str) -> dict:
        y = np.concatenate(pooled[name][0])
        s = np.concatenate(pooled[name][1])
        ts = np.concatenate([np.full(len(pooled[name][0][k]), strict if name == "A" else thresholds[sc]) for k, sc in enumerate(scenes)])
        return {"recall": float((s[y == 1] >= ts[y == 1]).mean()), "false_alarm_rate": float((s[y == 0] >= ts[y == 0]).mean()),
                "auc": float(roc_auc_score(y, s)), "n": int(len(y))}

    # Test 2: CAUCAFall with B trained on everything
    all_idx = list(range(len(clips)))
    t_b = oof_threshold(clips, feats, groups, cfg, all_idx)
    model_b = fit(clips, feats, all_idx)
    sa = np.array([clip_score(live, c, cfg) for c in cauca])
    sb = np.array([clip_score(model_b, c, cfg) for c in cauca])
    A = {"le2i_pooled": pooled_rates("A"), "cauca": rates(yc, sa, strict)}
    B = {"le2i_pooled": pooled_rates("B"), "cauca": rates(yc, sb, t_b)}
    adopt, checks = decide(A, B)
    out = {"data_source": "UR Fall + GMDCSA24 + Le2i (4 scenes) for training; Le2i leave-one-scene-out and CAUCAFall for testing",
           "n_train_old": n_old, "n_le2i": len(le2i), "le2i_falls": int(sum(c["label"] for c in le2i)), "budget": BUDGET,
           "A_live_classifier": A, "B_with_le2i": B, "per_scene": per_scene, "rule_checks": checks,
           "decision": "adopt B" if adopt else "keep A"}
    Path("outputs/results/fall_more_data.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("A_live_classifier", "B_with_le2i", "rule_checks", "decision")}, indent=2))
    if a.write_model:
        joblib.dump({"model": model_b, "threshold": t_b}, "cache/fall/fall_classifier_le2i.joblib")


if __name__ == "__main__":
    main()

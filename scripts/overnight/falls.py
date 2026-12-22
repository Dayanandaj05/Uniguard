"""Stage 3, falls. Protocol and choice rules are fixed here, in a commit made before any result.

PRIMARY: leave one subject out on CAUCAFall (10 subjects). Each fold trains on the other 9 subjects plus UR Fall,
GMDCSA24 and Le2i. Everything that is chosen (pose model, features, classifier, threshold) is chosen inside the
fold, on grouped 5-fold out-of-fold scores of the 9 training subjects' clips.
SECONDARY: train and choose without any CAUCAFall clip, then score CAUCAFall (comparable with the earlier result).
REPORTED THRESHOLDS: `acc` = best balanced accuracy on the inner scores (the headline accuracy);
`recall85` = highest threshold with inner recall of at least 0.85 (the live setting).
CHOICE among candidates: highest inner balanced accuracy at `acc`; ties go to the earlier candidate in the grid.

    python scripts/overnight/falls.py                # pose v8n, plus v8m when its keypoints exist
CAUCAFall has been scored several times before this run; say so wherever these numbers are quoted.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.features.windows import window_bounds  # noqa: E402
from src.person.fall_classifier import track_features  # noqa: E402
from src.person.fall_rich import RichModel, rich_features  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

OUT = Path("outputs/overnight")
POSE = {"v8n": {"urgm": ["cache/distress_keypoints/fall_tuning", "cache/distress_keypoints/heldout/falls"],
                "le2i": ["cache/distress_keypoints/le2i"], "cauca": ["cache/distress_keypoints/cauca"]},
        "v8m": {"urgm": ["cache/overnight/kp_v8m/urgm"], "le2i": ["cache/overnight/kp_v8m/le2i"],
                "cauca": ["cache/overnight/kp_v8m/cauca"]}}
FEATS = {"base": track_features, "rich": rich_features}
MODELS = {
    "rf": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                         random_state=42, n_jobs=-1),
    "extra": lambda: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                          random_state=42, n_jobs=-1),
    "gb": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                 l2_regularization=1.0, class_weight="balanced", random_state=42),
    "rf_hard": None,  # random forest refitted with its hardest training normals counted three times
}
RECALL = 0.85


def fit(name: str, X: np.ndarray, y: np.ndarray):
    if name != "rf_hard":
        return MODELS[name]().fit(X, y)
    first = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42,
                                   oob_score=True, n_jobs=-1).fit(X, y)
    hard = (y == 0) & (first.oob_decision_function_[:, 1] > 0.3)
    return MODELS["rf"]().fit(X, y, sample_weight=np.where(hard, 3.0, 1.0))


def load(pose: str) -> list[dict]:
    """Clips of one pose model with `name`, `set` and `group`."""
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        subject = {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}
    clips = []
    for part, folders in POSE[pose].items():
        for f in sorted(x for d in folders for x in Path(d).glob("*.json")):
            c = json.loads(f.read_text())
            group = subject[c["path"]] if part == "urgm" else f"{part}_{c['subject']}"
            clips.append({**c, "set": part, "group": group, "name": f"{part}/{c['path']}"})
    return sorted(clips, key=lambda c: c["name"])


def clip_matrix(clips: list[dict], kind: str, cfg) -> list[np.ndarray]:
    """Per clip: features of every usable track, most visible track first."""
    out = []
    for c in clips:
        tracks = sorted((np.asarray(t, dtype=np.float64) for t in c["tracks"]),
                        key=lambda t: -(t[..., 2] >= cfg["conf_min"]).sum())
        rows = [f for t in tracks if (f := FEATS[kind](t, c["fps"], cfg)) is not None]
        out.append(np.nan_to_num(np.stack(rows)) if rows else np.zeros((0, 1)))
    return out


def train(name: str, feats, y, idx):
    use = [i for i in idx if len(feats[i])]
    return fit(name, np.stack([feats[i][0] for i in use]), y[use])


def score(model, feats, idx) -> np.ndarray:
    return np.array([float(model.predict_proba(feats[i])[:, 1].max()) if len(feats[i]) else 0.0 for i in idx])


def threshold_acc(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    cuts = np.unique(s)
    cuts = np.concatenate([[0.5 * cuts[0]], (cuts[1:] + cuts[:-1]) / 2])
    bal = [((s[y == 1] >= t).mean() + (s[y == 0] < t).mean()) / 2 for t in cuts]
    best = int(np.argmax(bal))
    return float(cuts[best]), float(bal[best])


def threshold_recall(y: np.ndarray, s: np.ndarray) -> float:
    pos = np.sort(s[y == 1])
    return float(pos[int((1 - RECALL) * len(pos))])


def choose(data: dict, train_idx: list[int], judge_idx: list[int]) -> tuple[tuple, np.ndarray]:
    """Best candidate by grouped 5-fold out-of-fold scores; returns it with the scores of `judge_idx`."""
    best = None
    for pose, d in data.items():
        groups = d["groups"][train_idx]
        folds = [(np.array(train_idx)[a], np.array(train_idx)[b])
                 for a, b in GroupKFold(5).split(train_idx, groups=groups)]
        for kind, feats in d["feats"].items():
            for name in MODELS:
                oof = np.full(len(d["y"]), np.nan)
                for tr, te in folds:
                    oof[te] = score(train(name, feats, d["y"], tr), feats, te)
                s = oof[judge_idx]
                bal = threshold_acc(d["y"][judge_idx], s)[1]
                if best is None or bal > best[0]:
                    best = (bal, (pose, kind, name), s)
    return best[1], best[2]


def metrics(y: np.ndarray, hit: np.ndarray, s: np.ndarray, groups: np.ndarray) -> dict:
    """Accuracy and friends, with a 95% bootstrap interval over subjects."""
    from sklearn.metrics import roc_auc_score

    def one(i: np.ndarray) -> dict:
        t, h = y[i], hit[i]
        tp, fn = int((h & (t == 1)).sum()), int((~h & (t == 1)).sum())
        fp, tn = int((h & (t == 0)).sum()), int((~h & (t == 0)).sum())
        rec, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        pre = tp / max(tp + fp, 1)
        return {"accuracy": (tp + tn) / len(i), "balanced_accuracy": (rec + spec) / 2, "recall": rec,
                "precision": pre, "f1": 2 * pre * rec / max(pre + rec, 1e-9), "false_alarm_rate": 1 - spec,
                "tp": tp, "fn": fn, "fp": fp, "tn": tn}

    rng = np.random.default_rng(42)
    by = [np.where(groups == g)[0] for g in np.unique(groups)]
    boot = [one(np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))]))["accuracy"] for _ in range(2000)]
    return {**one(np.arange(len(y))), "auc": float(roc_auc_score(y, s)), "n": int(len(y)), "groups": len(by),
            "majority_baseline": float(max(y.mean(), 1 - y.mean())),
            "accuracy_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def main() -> None:
    cfg = load_pose_rules_config()
    data = {}
    base_names = None
    for pose in POSE:
        clips = load(pose)
        names = [c["name"] for c in clips]
        if not any(c["set"] == "cauca" for c in clips) or (base_names and names != base_names):
            print(f"{pose}: keypoints missing or incomplete ({len(clips)} clips), skipped")
            continue
        base_names = base_names or names
        data[pose] = {"clips": clips, "y": np.array([c["label"] for c in clips]),
                      "groups": np.array([c["group"] for c in clips]),
                      "feats": {k: clip_matrix(clips, k, cfg) for k in FEATS}}
        print(pose, len(clips), "clips", flush=True)
    d0 = data["v8n"]
    y, groups = d0["y"], d0["groups"]
    cauca = [i for i, c in enumerate(d0["clips"]) if c["set"] == "cauca"]
    others = [i for i, c in enumerate(d0["clips"]) if c["set"] != "cauca"]
    result = {"data_source": "CAUCAFall (evaluation); UR Fall, GMDCSA24, Le2i (training)", "pose_models": list(data),
              "note": "CAUCAFall had been scored several times before this run"}

    # primary: leave one CAUCAFall subject out
    s_all = np.zeros(len(y))
    hits = {"acc": np.zeros(len(y), bool), "recall85": np.zeros(len(y), bool)}
    folds = []
    for subject in sorted(set(groups[cauca])):
        test = [i for i in cauca if groups[i] == subject]
        inner = [i for i in cauca if groups[i] != subject]
        (pose, kind, name), s_inner = choose(data, others + inner, inner)
        d = data[pose]
        model = train(name, d["feats"][kind], y, others + inner)
        s_all[test] = score(model, d["feats"][kind], test)
        thr = {"acc": threshold_acc(y[inner], s_inner)[0], "recall85": threshold_recall(y[inner], s_inner)}
        for k, t in thr.items():
            hits[k][test] = s_all[test] >= t
        folds.append({"subject": subject, "pose": pose, "features": kind, "model": name, "thresholds": thr})
        print(folds[-1], flush=True)
    result["primary_leave_one_subject_out"] = {
        "folds": folds, **{k: metrics(y[cauca], h[cauca], s_all[cauca], groups[cauca]) for k, h in hits.items()}}

    # secondary: nothing from CAUCAFall in training or choosing
    (pose, kind, name), s_inner = choose(data, others, others)
    d = data[pose]
    s = score(train(name, d["feats"][kind], y, others), d["feats"][kind], cauca)
    thr = {"acc": threshold_acc(y[others], s_inner)[0], "recall85": threshold_recall(y[others], s_inner)}
    result["secondary_cross_dataset"] = {"pose": pose, "features": kind, "model": name, "thresholds": thr,
                                         **{k: metrics(y[cauca], s >= t, s, groups[cauca]) for k, t in thr.items()}}

    # live candidate: trained on everything, chosen and thresholded on grouped out-of-fold scores
    every = others + cauca
    (pose, kind, name), s_inner = choose(data, every, every)
    d = data[pose]
    clf = train(name, d["feats"][kind], y, every)
    live_t = threshold_recall(y[every], s_inner)
    model = RichModel(clf) if kind == "rich" else clf
    result["live_model"] = {"pose": pose, "features": kind, "model": name, "threshold": live_t,
                            "oof_recall": float((s_inner[y[every] == 1] >= live_t).mean()),
                            "oof_false_alarm_rate": float((s_inner[y[every] == 0] >= live_t).mean())}

    # false alarms on surveillance normals (MEVA), one decision per tracked person
    folder = Path("cache/alarms/meva") if pose == "v8n" else Path("cache/e10_meva/live")
    tracks_hit = tracks = 0
    seconds = 0.0
    for f in sorted(folder.glob("*.json")):
        c = json.loads(f.read_text())
        seconds += c["num_frames"] / c["fps"]
        for track in c["tracks"]:
            k = np.asarray(track)
            if kind == "rich":
                p = [v for a, b in window_bounds(c["num_frames"], c["fps"])
                     if (v := model.window_score(k[a:b], c["fps"], cfg)) is not None]
            else:
                p = [float(clf.predict_proba(v[None])[0, 1]) for a, b in window_bounds(c["num_frames"], c["fps"])
                     if (v := track_features(k[a:b], c["fps"], cfg)) is not None]
            tracks += bool(p)
            tracks_hit += bool(p) and max(p) >= live_t
    result["live_model"]["meva"] = {"tracks_flagged": tracks_hit, "tracks": tracks, "hours": seconds / 3600}

    Path("cache/overnight").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": live_t, "pose": pose}, "cache/overnight/fall_overnight.joblib")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "falls.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("primary_leave_one_subject_out", "secondary_cross_dataset", "live_model")
                      if k in result} | {"primary_leave_one_subject_out": {
                          k: result["primary_leave_one_subject_out"][k] for k in hits}}, indent=1))


if __name__ == "__main__":
    main()

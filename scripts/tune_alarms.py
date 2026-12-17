"""Choose alert settings that cut false alarms, from tuning clips and validation scores only.

Rule, fixed before looking at any result: each module may fire on at most 5% of the NORMAL tuning
clips, and within that keeps as much as possible of what it should catch. The fall threshold comes from
leave-one-subject-out predictions, because the fall model was trained on these clips.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_person_threshold import max_person_score
from src.experts.distress import distress_cues
from src.features.windows import window_bounds
from src.models.person_crime import PersonCrime
from src.person.fall_classifier import clip_features, clip_score
from src.person.pose_rules import load_pose_rules_config
from train_fall_classifier import FOLDERS, MODELS

BUDGET = 0.05
HOLDS = (1.0, 2.0, 3.0)
CUES = ("lying down", "crouching", "hands covering face", "raising hands")


def threshold_at_budget(normal: Sequence[float], current: float, budget: float = BUDGET) -> float:
    """Lowest threshold, not below `current`, that at most `budget` of the normal scores reach."""
    ordered = np.sort(np.asarray(normal, dtype=float))[::-1]
    allowed = int(budget * len(ordered))
    if len(ordered) <= allowed:
        return current
    return max(current, float(np.nextafter(ordered[allowed], np.inf)))


def persistent(scores: Sequence[float]) -> float:
    """The score the two-window rule acts on: one window decides alone."""
    return float(scores[0]) if len(scores) == 1 else float(max(min(a, b) for a, b in zip(scores, scores[1:])))


def posture_cues(clip: dict, cfg: dict, hold: float) -> set[str]:
    return {c for k in clip["tracks"] for s, e in window_bounds(clip["num_frames"], clip["fps"])
            for c in distress_cues(np.asarray(k)[s:e], clip["fps"], cfg, dict.fromkeys(CUES, hold))}


def fall_scores(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-subject-out fall probabilities (same procedure as training) and labels."""
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        subject = {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}
    clips = [json.loads(f.read_text()) for d in FOLDERS for f in sorted(Path(d).glob("*.json"))]
    y = np.array([c["label"] for c in clips])
    groups = np.array([subject[c["path"]] for c in clips])
    usable = [clip_features(c, cfg) for c in clips]
    name = json.loads(Path("outputs/results/fall_classifier_cv.json").read_text())["chosen"]
    oof = np.zeros(len(clips))
    for g in np.unique(groups):
        fit = [i for i in range(len(clips)) if groups[i] != g and usable[i]]
        model = MODELS[name]().fit(np.stack([usable[i][0] for i in fit]), y[fit])
        for i in np.where(groups == g)[0]:
            oof[i] = clip_score(model, clips[i], cfg)
    return oof, y


def person_validation(features: str, weights: str, threshold: float) -> dict[str, float]:
    """Recall and false alarms of the per-person model on its UCF validation videos."""
    from sklearn.model_selection import train_test_split

    saved = torch.load(weights, map_location="cpu", weights_only=True)
    model = PersonCrime(len(saved["classes"]))
    model.load_state_dict(saved["state"])
    model.eval()
    d = np.load(features)
    y = d["labels"]
    feats, mask = torch.from_numpy(d["feats"].reshape(len(y), -1, 16, 1280)), torch.from_numpy(d["mask"].reshape(len(y), -1))
    train_all = np.flatnonzero(d["split"] == "train")
    _, val = train_test_split(train_all, test_size=0.2, stratify=y[train_all], random_state=42)
    hit = np.array([max_person_score(model, feats[i], mask[i]) >= threshold for i in val])
    return {"recall": float(hit[y[val] > 0].mean()), "false_alarm_rate": float(hit[y[val] == 0].mean())}


def main() -> None:
    cfg = load_pose_rules_config()
    clips = [json.loads(f.read_text()) for f in sorted(Path("cache/alarms/tuning").glob("*.json"))]
    normal = np.array([c["label"] == 0 for c in clips])
    report: dict = {"data_source": "distress tuning clips (UR Fall, GMDCSA24); RWF and UCF validation",
                    "budget": BUDGET, "n_normal": int(normal.sum()), "n_fall": int((~normal).sum())}

    oof, y = fall_scores(cfg)
    current = json.loads(Path("outputs/results/fall_classifier_cv.json").read_text())["threshold"]
    t = threshold_at_budget(oof[y == 0], current)
    report["fall"] = {"threshold": t, **{n: {"recall": float((oof[y == 1] >= v).mean()),
                                             "false_alarm_rate": float((oof[y == 0] >= v).mean())}
                                         for n, v in (("before", current), ("after", t))}}

    posture = {}
    for hold in HOLDS:
        cues = [posture_cues(c, cfg, hold) for c in clips]
        posture[str(hold)] = {cue: {"normal_rate": float(np.mean([cue in s for s, n in zip(cues, normal) if n])),
                                    "fall_rate": float(np.mean([cue in s for s, n in zip(cues, normal) if not n]))}
                              for cue in CUES}
    report["posture_by_hold_seconds"] = posture

    cata = np.array([persistent(c["cata"]) for c in clips])
    now = json.loads(Path("configs/cata_thresholds.json").read_text())["t1_potential"]
    t = threshold_at_budget(cata[normal], now)
    val = np.load("cache/kaggle_runs/cata-thresholds/out/cata_val_scores.npz")
    report["violence"] = {"t1_potential": t, **{n: {
        "normal_clip_rate": float((cata[normal] >= v).mean()),
        "rwf_val_recall": float((val["scores"][val["labels"] == 1] >= v).mean()),
        "rwf_val_false_alarm_rate": float((val["scores"][val["labels"] == 0] >= v).mean())}
        for n, v in (("before", now), ("after", t))}}

    person = np.array([max((p for w in c["people"] for _, p in w.values()), default=0.0) for c in clips])
    saved = torch.load("weights/person_crime.pt", map_location="cpu", weights_only=True)
    now = float(saved["threshold"])
    t = threshold_at_budget(person[normal], now)
    report["suspicious"] = {"threshold": t, **{n: {
        "normal_clip_rate": float((person[normal] >= v).mean()),
        "ucf_val": person_validation("cache/person/ucf_person.npz", "weights/person_crime.pt", v)}
        for n, v in (("before", now), ("after", t))}}

    Path("outputs/results/alarm_tuning.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

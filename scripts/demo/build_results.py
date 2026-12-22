"""Numbers shown on the demo's Results screen, read from result files (written to configs/demo_results.json).

    python scripts/demo/build_results.py

The only new computation is the fall classifier on the cached CAUCAFall keypoints at the demo threshold, so the screen
matches what the demo does. It is one more read of CAUCAFall (the fourth); nothing is chosen from it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.person.fall_classifier import clip_score, load_fall_model  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402


def load(p: str) -> dict:
    return json.loads(Path(p).read_text())


def rates(tp: float, fn: float, fp: float, tn: float) -> dict:
    recall, spec, prec = tp / (tp + fn), tn / (tn + fp), tp / (tp + fp) if tp + fp else 0.0
    n = tp + fn + fp + tn
    return {"accuracy": (tp + tn) / n, "balanced_accuracy": (recall + spec) / 2, "recall": recall, "precision": prec,
            "f1": 2 * prec * recall / (prec + recall) if prec + recall else 0.0, "false_alarm_rate": 1 - spec,
            "majority_baseline": max(tp + fn, fp + tn) / n}


def from_cm(cm: list) -> dict:
    (tn, fp), (fn, tp) = cm
    return rates(tp, fn, fp, tn)


def rlvs_rates() -> dict:
    """Rates at 0.5 from the saved RLVS test scores of the RLVS-trained CATA model."""
    d = np.load("cache/kaggle_runs/cata-rlvs2/out/cata_test_scores.npz")
    y, hit = d["labels"], d["scores"] >= 0.5
    return rates((hit & (y == 1)).sum(), (~hit & (y == 1)).sum(), (hit & (y == 0)).sum(), (~hit & (y == 0)).sum())


def main() -> None:
    demo = yaml.safe_load(Path("configs/demo.yaml").read_text())
    final = load("outputs/results/final_rwf_test.json")
    e13 = load(sorted(map(str, Path("outputs/experiments").glob("*_e13_second_test/summary.json")))[-1])
    cv = load("outputs/results/fall_classifier_cv.json")
    cfg, saved = load_pose_rules_config(), load_fall_model(demo["weights"]["fall"])
    clips = [json.loads(f.read_text()) for f in sorted(Path("cache/distress_keypoints/cauca").glob("*.json"))]
    y = np.array([c["label"] for c in clips])
    hit = np.array([clip_score(saved["model"], c, cfg) for c in clips]) >= demo["thresholds"]["fall"]
    fall = rates((hit & (y == 1)).sum(), (~hit & (y == 1)).sum(), (hit & (y == 0)).sum(), (~hit & (y == 0)).sum())
    sweep = load("outputs/results/alarm_budget_sweep.json")["rows"][1]["suspicious"]
    person = load("outputs/results/e4_person_crime.json")["test"]
    pos = sum(v for k, v in person["n"].items() if k != "Normal")
    neg = person["n"]["Normal"]
    r, f = person["recall_at_threshold"], person["false_alarm_rate"]
    rows = [
        {"category": "Violence", "model": "CATA CNN-LSTM (in this demo)", "dataset": "RWF-2000", "n": 400,
         "protocol": f"official test folder, demo threshold {demo['thresholds']['violence_potential']:.3f}",
         **from_cm(e13["cata"]["standard"]["confusion_matrix"])},
        {"category": "Violence", "model": "Same design trained on RLVS (paper 1's dataset)", "dataset": "RLVS", "n": 300,
         "protocol": "our own 70/15/15 split, threshold 0.5; not the demo weights",
         **rlvs_rates()},
        {"category": "Violence", "model": "VideoMAE-Base fine-tuned (benchmark, optional)", "dataset": "RWF-2000", "n": 400,
         "protocol": "official test folder, threshold 0.306 set on validation",
         **from_cm(final["scorers"]["videomae_finetuned"]["confusion_matrix"])},
        {"category": "Falls", "model": "Random forest on pose features (in this demo)", "dataset": "CAUCAFall", "n": len(clips),
         "protocol": f"trained on other datasets, demo threshold {demo['thresholds']['fall']:.3f}", **fall},
        {"category": "Suspicious activity", "model": "Per-person CNN-LSTM (in this demo)", "dataset": "UCF-Crime subset",
         "n": pos + neg, "protocol": "test list at the training threshold 0.895 (the demo uses a stricter 0.965)",
         **rates(r * pos, (1 - r) * pos, f * neg, (1 - f) * neg)},
        {"category": "Suspicious activity", "model": "Per-person CNN-LSTM (in this demo)", "dataset": "UCF-Crime subset",
         "n": 111, "protocol": "validation videos at the demo threshold 0.965",
         **rates(sweep["recall"] * 71, (1 - sweep["recall"]) * 71, sweep["false_alarm_rate"] * 40,
                 (1 - sweep["false_alarm_rate"]) * 40)},
    ]
    papers = [
        {"paper": "P1: CATA MobileNetV2-LSTM", "dataset": "Real Life Violence Situations (RLVS)", "reported": "97% accuracy"},
        {"paper": "P2: multi-modal distress detection", "dataset": "evaluation set for pose not named; FER-2013 for emotion",
         "reported": "pose classification 74.29%, overall 78.33%; emotion 71.24%"},
        {"paper": "P3: suspicious activity (YOLOv8, DeepSORT, CNN-LSTM)", "dataset": "selected UCF-Crime categories",
         "reported": "89.2% accuracy; test protocol not stated"},
    ]
    Path("configs/demo_results.json").write_text(json.dumps(
        {"data_source": "result files under outputs/ and cache/kaggle_runs; see scripts/demo/build_results.py",
         "fall_training_loso": {"recall": demo["fall_threshold_cost"]["recall_loso"],
                                "false_alarm_rate": demo["fall_threshold_cost"]["false_alarm_rate_loso"], "n": cv["n"]},
         "rows": rows, "papers": papers,
         "note": "Work in progress: larger models are training overnight; their results are not included here."}, indent=2))
    for x in rows:
        print(x["category"], x["dataset"], x["n"], f"acc {x['accuracy']:.3f}", f"recall {x['recall']:.3f}",
              f"FA {x.get('false_alarm_rate', float('nan')):.3f}")


if __name__ == "__main__":
    main()

"""Suspicious module: require the person score to hold for two consecutive windows (like the CATA rule)?

Today one window at or above the threshold raises a Potential alert. The alternative: a person must score at or above
the threshold in two consecutive windows. For each rule the threshold is set so that at most 10% of the NORMAL
distress tuning clips (cache/alarms/tuning, per-person window scores) reach it (the live standard budget).
Then recall and false alarms are read on the UCF validation videos (the same 20% of train that set the live
threshold; clips of one person are consecutive in the 8 sampled positions per video, which only roughly matches 2.5 s
window steps) and on MEVA normal footage (not tuned on, not hand-checked): alerts per hour.

ADOPTION RULE, fixed before running: UCF validation recall of "two consecutive" is at least 10 points above the single
window rule's, its UCF validation false-alarm rate is not above the single-window rule's by more than 2 points, and
its MEVA alerts are at most the single-window rule's plus 1. Otherwise nothing changes.
Writes outputs/results/suspicious_persistence.json. Changes no live setting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for
from src.models.person_crime import PersonCrime

BUDGET = 0.10


def person_series(clip: dict) -> dict[str, list[float]]:
    """{track id: score in each window (0 where the person was not scored)}."""
    ids = {t for w in clip["people"] for t in w}
    return {t: [float(w[t][1]) if t in w else 0.0 for w in clip["people"]] for t in ids}


def video_score(series: list[list[float]], k: int) -> float:
    """Highest over people of the best run-of-k minimum (k=1: plain maximum)."""
    best = 0.0
    for s in series:
        if len(s) >= k:
            best = max(best, max(min(s[i:i + k]) for i in range(len(s) - k + 1)))
    return best


def ucf_series(path: str, weights: str) -> tuple[list[list[list[float]]], np.ndarray]:
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    model = PersonCrime(len(saved["classes"]))
    model.load_state_dict(saved["state"])
    model.eval()
    d = np.load(path)
    y = d["labels"]
    feats = torch.from_numpy(d["feats"].reshape(len(y), 8, 3, 16, 1280))   # [video, position, person, T, D]
    mask = torch.from_numpy(d["mask"].reshape(len(y), 8, 3))
    train_all = np.flatnonzero(d["split"] == "train")
    _, val = train_test_split(train_all, test_size=0.2, stratify=y[train_all], random_state=42)
    out = []
    for i in val:
        per_person = []
        for p in range(3):
            pos = [t for t in range(8) if mask[i, t, p]]
            if not pos:
                continue
            with torch.no_grad():
                pr = 1 - torch.softmax(model(feats[i, pos, p].float()), -1)[:, 0]
            series = np.zeros(8)
            series[pos] = pr.numpy()
            per_person.append(series.tolist())
        out.append(per_person)
    return out, y[val]


def main() -> None:
    tuning = [json.loads(f.read_text()) for f in sorted(Path("cache/alarms/tuning").glob("*.json"))]
    normal = [c for c in tuning if c["label"] == 0]
    ucf, y = ucf_series("cache/person/ucf_person.npz", "weights/person_crime.pt")
    meva = [json.loads(f.read_text()) for f in sorted(Path("cache/alarms/meva").glob("*.json"))]
    hours = sum(c["num_frames"] / c["fps"] for c in meva) / 3600
    out: dict = {"data_source": "distress tuning normal clips (threshold); UCF-Crime val (recall); MEVA normal footage (alerts)",
                 "budget": BUDGET, "meva_hours": hours}
    for name, k in (("single_window", 1), ("two_consecutive", 2)):
        t = threshold_for(np.array([video_score(list(person_series(c).values()), k) for c in normal]), BUDGET)
        s = np.array([video_score(v, k) for v in ucf])
        n_meva = sum(sum(video_score([p], k) >= t for p in person_series(c).values()) for c in meva)
        out[name] = {"threshold": t, "ucf_val_recall": float((s[y > 0] >= t).mean()),
                     "ucf_val_false_alarm_rate": float((s[y == 0] >= t).mean()), "meva_alerts": int(n_meva),
                     "normal_tuning_clip_rate": float(np.mean([video_score(list(person_series(c).values()), k) >= t for c in normal]))}
    a, b = out["single_window"], out["two_consecutive"]
    out["rule"] = {"recall_up_10pts": b["ucf_val_recall"] - a["ucf_val_recall"] >= 0.10,
                   "false_alarms_not_up_more_than_2pts": b["ucf_val_false_alarm_rate"] <= a["ucf_val_false_alarm_rate"] + 0.02,
                   "meva_at_most_plus_1": b["meva_alerts"] <= a["meva_alerts"] + 1}
    out["decision"] = "adopt two consecutive windows" if all(out["rule"].values()) else "keep the single-window rule"
    Path("outputs/results/suspicious_persistence.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

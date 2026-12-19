"""Step 2 of the fall sequence-model rule (see fall_sequence_model.py): ONE CAUCAFall check, no tuning.

Chosen before running: the AVERAGE of CNN and forest (higher out-of-fold recall than the CNN alone in step 1),
trained on all UR Fall + GMDCSA24 + Le2i clips, at the out-of-fold 5% threshold from step 1 (0.863).
Adopt only if CAUCAFall AUC >= 0.906 - 0.02 AND recall at that threshold >= the live forest's (0.14 at 0.841).
CAUCAFall has now been used three times (disclosed). Refuses to overwrite its result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fall_sequence_model import LE2I, OLD, SEEDS, cnn_scores, load, sequence, train_cnn
from src.person.fall_classifier import clip_features, clip_score
from src.person.pose_rules import load_pose_rules_config

OUT = Path("outputs/results/fall_sequence_cauca.json")


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the CAUCAFall check is run once.")
    cfg = load_pose_rules_config()
    step1 = json.loads(Path("outputs/results/fall_sequence_model.json").read_text())
    thr = step1["average"]["threshold"]
    clips = load(OLD) + load([LE2I])
    seqs, feats = [sequence(c, cfg) for c in clips], [clip_features(c, cfg) for c in clips]
    keep = [i for i in range(len(clips)) if seqs[i] is not None and feats[i]]
    y = np.array([clips[i]["label"] for i in keep])
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42)
    rf.fit(np.stack([feats[i][0] for i in keep]), y)
    nets = [train_cnn(np.stack([seqs[i] for i in keep]), y, s) for s in SEEDS]
    cauca = load(["cache/distress_keypoints/cauca"])
    cs = [sequence(c, cfg) for c in cauca]
    ok = [i for i, s in enumerate(cs) if s is not None]
    yc = np.array([cauca[i]["label"] for i in ok])
    s_rf = np.array([clip_score(rf, cauca[i], cfg) for i in ok])
    s_cnn = cnn_scores(nets, np.stack([cs[i] for i in ok]))
    s = (s_rf + s_cnn) / 2
    live = joblib.load("cache/fall/fall_classifier.joblib")
    s_live = np.array([clip_score(live["model"], cauca[i], cfg) for i in ok])
    res = {"data_source": "CAUCAFall v4 (held out; third use, no tuning)", "n": len(ok), "falls": int(yc.sum()),
           "unscorable_clips": len(cauca) - len(ok), "threshold": thr,
           "average": {"auc": float(roc_auc_score(yc, s)), "recall": float((s[yc == 1] >= thr).mean()),
                       "false_alarm_rate": float((s[yc == 0] >= thr).mean())},
           "live_forest": {"auc": float(roc_auc_score(yc, s_live)), "recall": float((s_live[yc == 1] >= live["threshold"]).mean()),
                           "false_alarm_rate": float((s_live[yc == 0] >= live["threshold"]).mean()), "threshold": live["threshold"]}}
    a, b = res["average"], res["live_forest"]
    res["rule"] = {"auc_not_down_0.02": a["auc"] >= 0.906 - 0.02, "recall_not_below_live": a["recall"] >= b["recall"]}
    res["decision"] = "adopt (then retune presets)" if all(res["rule"].values()) else "keep the live forest"
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    joblib.dump({"forest": rf, "threshold": thr}, "cache/fall/fall_sequence_forest.joblib")
    import torch
    torch.save([n.state_dict() for n in nets], "cache/fall/fall_sequence_cnn.pt")


if __name__ == "__main__":
    main()

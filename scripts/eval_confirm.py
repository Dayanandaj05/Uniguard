"""Should VideoMAE confirm CATA violence alerts? Decided by a rule fixed before any score was seen.

Inputs: outputs of scripts/score_confirm.py (CATA and VideoMAE scores per clip) for the RWF validation split and
the RLVS test split. The official RWF test is not used. t1 is CATA's live Potential threshold.
Rule:
 1. t_confirm = the highest VideoMAE threshold for which the combined rule (CATA >= t1 AND VideoMAE >= t_confirm)
    keeps RWF-validation recall within 5 points of CATA alone.
 2. ADOPT only if, with that t_confirm, (a) false alarms fall by at least 30% (relative) on RWF validation AND on
    RLVS test, and (b) RLVS-test recall falls by at most 5 points. Otherwise keep CATA alone.
Writes outputs/results/violence_confirm.json; --write_config also writes configs/violence_confirm.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def rates(df: pd.DataFrame, t1: float, t_confirm: float | None) -> dict[str, float]:
    hit = df.cata >= t1
    if t_confirm is not None:
        hit &= df.videomae >= t_confirm
    y = df.label.to_numpy()
    tp, fp = int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum())
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / n1
    return {"recall": recall, "false_alarm_rate": fp / n0, "precision": precision,
            "f1": 2 * precision * recall / max(precision + recall, 1e-9), "true_positives": tp, "false_positives": fp}


def choose_threshold(val: pd.DataFrame, t1: float, max_recall_loss: float = 0.05) -> float:
    base = rates(val, t1, None)["recall"]
    flagged = np.sort(val.videomae[val.cata >= t1].unique())
    best = float(flagged[0])
    for t in flagged:
        if rates(val, t1, float(t))["recall"] >= base - max_recall_loss:
            best = float(t)
    return best


def decide(val_alone: dict, val_comb: dict, rl_alone: dict, rl_comb: dict) -> tuple[bool, dict[str, bool]]:
    def fall(a: dict, b: dict) -> bool:
        return a["false_alarm_rate"] > 0 and (a["false_alarm_rate"] - b["false_alarm_rate"]) / a["false_alarm_rate"] >= 0.30

    checks = {"val_false_alarms_down_30pct": fall(val_alone, val_comb),
              "rlvs_false_alarms_down_30pct": fall(rl_alone, rl_comb),
              "rlvs_recall_loss_at_most_5pts": rl_alone["recall"] - rl_comb["recall"] <= 0.05}
    return all(checks.values()), checks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default="cache/kaggle_runs/confirm-scores/out")
    ap.add_argument("--write_config", action="store_true")
    a = ap.parse_args()
    t1 = json.loads(Path("configs/cata_thresholds.json").read_text())["t1_potential"]
    val = pd.read_csv(Path(a.scores) / "rwf_val.csv")
    rl = pd.read_csv(Path(a.scores) / "rlvs_test.csv")
    t = choose_threshold(val, t1)
    out = {"data_source": "RWF-2000 validation split (256) and RLVS test split (300); official RWF test not used",
           "t1_cata_potential": t1, "t_confirm": t, "n": {"rwf_val": len(val), "rlvs_test": len(rl)},
           "auc": {name: {"cata": float(roc_auc_score(d.label, d.cata)), "videomae": float(roc_auc_score(d.label, d.videomae))}
                   for name, d in (("rwf_val", val), ("rlvs_test", rl))},
           "cata_alone": {"rwf_val": rates(val, t1, None), "rlvs_test": rates(rl, t1, None)},
           "cata_plus_videomae": {"rwf_val": rates(val, t1, t), "rlvs_test": rates(rl, t1, t)}}
    adopt, checks = decide(out["cata_alone"]["rwf_val"], out["cata_plus_videomae"]["rwf_val"],
                           out["cata_alone"]["rlvs_test"], out["cata_plus_videomae"]["rlvs_test"])
    out |= {"rule_checks": checks, "decision": "adopt" if adopt else "keep CATA alone"}
    Path("outputs/results/violence_confirm.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    if a.write_config:
        Path("configs/violence_confirm.json").write_text(json.dumps(
            {"enabled": adopt, "t_confirm": t, "downgrade": 0.5, "t1_when_chosen": t1,
             "chosen_on": "RWF validation; scripts/eval_confirm.py"}, indent=2))


if __name__ == "__main__":
    main()

"""Compare fusion structures out-of-fold on RWF validation + distress tuning clips. No test or held-out data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.fusion.fusion import grouped_kfold_oof
from src.person.pose_rules import load_pose_rules_config
from train_fusion import fall_score

F = Path("cache/fusion/features")


def main() -> None:
    df = pd.read_csv(F / "features.csv")
    cfg = load_pose_rules_config()
    df["fall"] = [fall_score(F / f, cfg) for f in df.tracks_file]
    rwf = (df.source == "rwf").to_numpy()
    violence = df[rwf].reset_index(drop=True)

    def oof(cols: list[str]) -> np.ndarray:
        """Violence-only fusion, trained on RWF rows; distress rows get the mean of the fold models."""
        X = np.full((len(violence), 5), np.nan)
        order = ["own", "pretrained", "fall", "motion", "person_count"]
        for c in cols:
            X[:, order.index(c)] = violence[c]
        res = grouped_kfold_oof(X, violence.label, violence.group, data_source="rwf2000_val")
        full = np.full((len(df), 5), np.nan)
        for c in cols:
            full[:, order.index(c)] = df[c]
        score = res["model"].predict_proba(full) if "model" in res else np.full(len(df), np.nan)
        score[rwf] = res["oof_df"]["score"].to_numpy()
        return score

    def auc(score: np.ndarray, mask: np.ndarray) -> float:
        return float(roc_auc_score(df.label[mask], score[mask]))

    raw = df[["own", "pretrained"]].copy()
    for c in raw:  # log-odds keep the spread of scores that sit close to 0 or 1
        p = df[c].clip(1e-6, 1 - 1e-6)
        df[c + "_logit"] = np.log(p / (1 - p))
    everything, distress = np.ones(len(df), bool), ~rwf
    rows = {}
    singles = {"own": df.own.to_numpy(), "videomae": df.pretrained.to_numpy(), "fall_rule": df.fall.to_numpy(),
               "max_own_fall": np.maximum(df.own, df.fall).to_numpy()}
    for name, s in singles.items():
        rows[name] = {"violence_rwf_val": auc(s, rwf), "distress_tuning": auc(s, distress), "pooled": auc(s, everything)}
    for cols in (["own", "pretrained"], ["own", "pretrained", "motion"]):
        v = oof(cols)
        name = "violence_fusion_" + "_".join(cols)
        rows[name] = {"violence_rwf_val": auc(v, rwf)}
        if np.isfinite(v).all():
            both = np.maximum(v, df.fall)
            rows["per_category_max_" + "_".join(cols)] = {
                "violence_rwf_val": auc(both, rwf), "distress_tuning": auc(both, distress), "pooled": auc(both, everything)}
    for c in ("own", "pretrained"):
        df[c], violence[c] = df[c + "_logit"], df.loc[rwf, c + "_logit"].to_numpy()
    v = oof(["own", "pretrained"])
    both = np.maximum(v, df.fall)
    rows["violence_fusion_logit"] = {"violence_rwf_val": auc(v, rwf)}
    rows["per_category_max_logit"] = {"violence_rwf_val": auc(both, rwf), "distress_tuning": auc(both, distress),
                                      "pooled": auc(both, everything)}
    df[["own", "pretrained"]] = raw
    out = {"data_source": "rwf2000_val + distress_tuning (out-of-fold for violence rows)",
           "note": "Optimistic: experts and fall thresholds were selected on these clips.", "auc": rows}
    Path("outputs/results/fusion_variants.json").write_text(json.dumps(out, indent=2))
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    main()

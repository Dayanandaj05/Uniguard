"""Grouped-CV logistic fusion on RWF validation + distress tuning clips, against the max-score rule.

Rule fixed in advance: adopt fusion only if its out-of-fold AUC beats max(own violence, fall score).
No test clips are involved. Both numbers are optimistic (heads were tuned on the RWF validation
clips, the fall rule on the distress clips).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fusion.fusion import grouped_kfold_oof
from src.person.pose_rules import evaluate_track_pose, load_pose_rules_config

COLUMNS = ["own", "pretrained", "fall", "motion", "person_count"]  # order of fusion.FEATURE_NAMES


def fall_score(tracks_file: Path, cfg: dict[str, Any]) -> float:
    """Highest fall-rule score of any track in any window; 0 unless the rule fires."""
    from src.features.windows import window_bounds

    d = json.loads(tracks_file.read_text())
    best = 0.0
    for s, e in window_bounds(d["num_frames"], d["fps"]):
        for t in d["tracks"]:
            res = evaluate_track_pose(np.asarray(t)[s:e], fps=d["fps"], config=cfg).fall
            if res.state == "yes":
                best = max(best, res.score)
    return best


def _auc(y: pd.Series, s: np.ndarray) -> float | None:
    return float(roc_auc_score(y, s)) if y.nunique() == 2 else None


def evaluate(df: pd.DataFrame, out_dir: Path | None = None) -> dict[str, Any]:
    """Compare fusion (with and without the motion/person shortcuts) to the max rule."""
    X = df[COLUMNS].to_numpy(float)
    res = grouped_kfold_oof(X, df.label, df.group, paths=list(df.path), output_dir=out_dir,
                            data_source="rwf2000_val + distress_tuning")
    no_context = X.copy()
    no_context[:, 3:] = np.nan
    ablated = grouped_kfold_oof(no_context, df.label, df.group, data_source="ablation")
    scores = {"fusion": res["oof_df"]["score"].to_numpy(),
              "fusion_without_motion_and_count": ablated["oof_df"]["score"].to_numpy(),
              "max_rule": np.maximum(df.own, df.fall).to_numpy()}
    groups = {"all": np.ones(len(df), bool), "rwf_only": (df.source == "rwf").to_numpy(),
              "distress_only": (df.source != "rwf").to_numpy()}
    auc = {k: {g: _auc(df.label[m], v[m]) for g, m in groups.items()} for k, v in scores.items()}
    return {"data_source": "rwf2000_val + distress_tuning", "n": len(df), "auc": auc,
            "adopt_fusion": auc["fusion"]["all"] > auc["max_rule"]["all"],
            "coefficients": res["metadata"]["submodels"],
            "note": "Out-of-fold, but inputs are optimistic: see the script docstring. No test data."}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features_dir", required=True, help="unzipped fusion_features folder")
    ap.add_argument("--model_dir", default="cache/fusion")
    ap.add_argument("--out", default="outputs/results/fusion_cv.json")
    a = ap.parse_args()
    folder = Path(a.features_dir)
    df = pd.read_csv(folder / "features.csv")
    cfg = load_pose_rules_config()
    df["fall"] = [fall_score(folder / f, cfg) for f in df.tracks_file]
    result = evaluate(df, Path(a.model_dir))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

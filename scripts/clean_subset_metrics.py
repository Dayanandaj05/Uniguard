"""RWF test scores with the clips that have a near-duplicate in train removed (scripts/rwf_duplicate_check.py).

Uses the per-clip scores the final test already saved; nothing is scored again.
Writes outputs/results/rwf_clean_subset.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

R = Path("outputs/results")


def main() -> None:
    dup = json.loads((R / "rwf_duplicate_check.json").read_text())
    flagged = {Path(f["test_clip"]).name for f in dup["flagged"]}
    df = pd.read_csv(R / "final_rwf_test.csv")
    clean = df[~df.path.isin(flagged)]
    out = {"data_source": "final_rwf_test.csv (400 RWF test clips) minus clips flagged by rwf_duplicate_check.json",
           "n_all": len(df), "n_removed": int(len(df) - len(clean)), "n_clean": len(clean), "removed_labels": df[df.path.isin(flagged)].label.value_counts().to_dict(),
           "auc": {m: {"all": float(roc_auc_score(df.label, df[m])), "clean": float(roc_auc_score(clean.label, clean[m]))}
                   for m in ("baseline", "finetuned", "cata", "videomae_finetuned")}}
    (R / "rwf_clean_subset.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

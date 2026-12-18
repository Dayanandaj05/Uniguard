"""Copy the headline held-out figures of each trained model into configs/model_results.json for the dashboard.

Sources are the result files named in each entry; rerun after any model is re-evaluated.
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path("outputs/results")


def main() -> None:
    final = json.loads((R / "final_rwf_test.json").read_text())["scorers"]["cata"]
    val = json.loads(Path("cache/kaggle_runs/cata-rwf/out/cata_rwf.json").read_text())["results"]["cata"]["val"]
    sus = json.loads((R / "e4_person_crime.json").read_text())["test"]
    fall = json.loads((R / "fall_heldout_cauca.json").read_text())["classifier"]
    out = {"source": "scripts/write_model_results.py from outputs/results and cache/kaggle_runs",
           "violence_cata": {"test_auc": final["auc"], "test_f1": final["f1"], "val_auc": val["auc"], "n_test": 400,
                             "from": "final_rwf_test.json; cata_rwf.json"},
           "suspicious": {"test_auc": sus["suspicious_auc"], "n_test": sum(sus["n"].values()), "from": "e4_person_crime.json"},
           "fall": {"test_f1": fall["f1"], "test_precision": fall["precision"], "test_recall": fall["recall"], "n_test": 100,
                    "from": "fall_heldout_cauca.json"}}
    Path("configs/model_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""CATA and fine-tuned VideoMAE scores on the same clips, to evaluate VideoMAE as a confirmation of CATA alerts.

Clips: our RWF-2000 validation split (256, carved from the train folder) and the RLVS test split (300, own
seeded split; neither model was trained on RLVS). The official RWF test is NOT read. Each clip is one window:
16 uniformly spaced frames, the same input both models were trained on.
Kaggle:
    python scripts/kaggle_job.py --user dayanandaj --name confirm-scores \
        --datasets vulamnguyen/rwf2000 mohamedmustafa/real-life-violence-situations-dataset \
        --kernels dayanandaj/uniguard-cata-rwf dayanandaj/uniguard-finetune-vmae -- scripts/score_confirm.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def from_output(member: str) -> Path:
    for archive in sorted(Path("/kaggle/input").rglob("out.zip")):
        with zipfile.ZipFile(archive) as z:
            if member in z.namelist():
                return Path(z.extract(member, "/kaggle/temp/weights"))
    raise FileNotFoundError(f"{member} is in no attached notebook output")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    ap.add_argument("--sets", nargs="+", default=["rwf_val", "rlvs_test"], choices=["rwf_val", "rlvs_val", "rlvs_test"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: clips per dataset")
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=True)
    import torch

    from src.features.videomae import finetuned_scorer
    from src.models.cata import load_cata
    from train_cata import load_small, predict, rlvs_items, rwf_items

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cata = load_cata(from_output("cata.pt")).to(device)
    videomae = finetuned_scorer(device, from_output("videomae_finetuned.pt"))
    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
    assert len(roots) == 1, roots
    rlvs = rlvs_items(Path("/kaggle/input"))
    sets = {"rwf_val": rwf_items(Path(a.split_csv), roots[0])["val"], "rlvs_val": rlvs["val"], "rlvs_test": rlvs["test"]}
    sets = {k: v for k, v in sets.items() if k in a.sets}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in sets.items():
        rows = []
        for path, label in (items[:a.limit] if a.limit else items):
            try:
                clip = load_small(path)
                rows.append({"path": path.name, "label": label, "cata": float(predict(cata, clip[None], device)[0]),
                             "videomae": videomae(list(clip))})
            except Exception as exc:
                print("failed", path.name, repr(exc), flush=True)
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
        print(name, len(rows), "of", len(items), flush=True)


if __name__ == "__main__":
    main()

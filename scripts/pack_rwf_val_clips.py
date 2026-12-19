"""Copy OUR validation clips (about 256, from the official train folder) into one folder, for local experiments.

Run on Kaggle (the job zips --out). Refuses any path outside the official train/ folder, so the official val folder
(our test set) is never copied.

    python scripts/kaggle_job.py --user U --name pack-val --datasets vulamnguyen/rwf2000 -- scripts/pack_rwf_val_clips.py
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_root", help="folder that contains train/ (default: found under /kaggle/input)")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    a = ap.parse_args()
    if a.data_root:
        root = Path(a.data_root)
    else:
        found = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
        if len(found) != 1:
            raise SystemExit(f"expected one RWF-2000 copy under /kaggle/input, found {found}")
        root = found[0]
    rows = [r for r in csv.DictReader(open(a.split_csv)) if r["split"] == "val"]
    bad = [r["path"] for r in rows if not r["path"].startswith("train/")]
    if bad:
        raise SystemExit(f"refusing to copy clips outside the official train folder, e.g. {bad[0]}")
    out = Path(a.out) / "rwf_val_clips"
    for r in rows:
        dest = out / r["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / r["path"], dest)
    shutil.copy2(a.split_csv, Path(a.out) / "rwf_split.csv")
    print(f"copied {len(rows)} validation clips to {out}")


if __name__ == "__main__":
    main()

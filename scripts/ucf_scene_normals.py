"""CATA segment scores for the UCF validation NORMAL videos (they live in the 38 GB training-normal zip; Kaggle job).

The first job (ucf_scene_scores.py) found the anomalous and test-normal videos but not these. Same segments, same CATA weights,
same output format. Reads only the files named in configs/ucf_val_normal_paths.json, by HTTP range requests.
  python scripts/kaggle_job.py --user dayanandaj --name ucf-scene-normals --kernels dayanandaj/uniguard-cata-rwf -- scripts/ucf_scene_normals.py
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ucf_features import BASE, read_frames
from ucf_normal import ARCHIVE, RangeFile, http_range


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", default="configs/ucf_val_normal_paths.json")
    ap.add_argument("--work", default="/kaggle/temp/ucfn")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from scripts.preprocess_rwf import motion_energy
    from src.models.cata import load_cata, score

    names = set(json.loads(Path(a.names).read_text()))
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    archive = next(p for p in Path("/kaggle/input").rglob("out.zip"))
    zipfile.ZipFile(archive).extract("cata.pt", "/kaggle/temp/w")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_cata("/kaggle/temp/w/cata.pt", device)
    with urllib.request.urlopen(urllib.request.Request(BASE + ARCHIVE, method="HEAD"), timeout=120) as r:
        size = int(r.headers["Content-Length"])
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(http_range(BASE + ARCHIVE), size), 8 << 20))
    rows = {}
    for m in z.infolist():
        name = Path(m.filename).name
        if name not in names:
            continue
        path = work / name
        with z.open(m) as src, path.open("wb") as dst:
            shutil.copyfileobj(src, dst, 8 << 20)
        seg = read_frames(path)
        path.unlink()
        if seg is not None:
            rows[name] = np.array([score(model, s, motion_energy(s))[0] for s in seg], dtype=np.float32)
    print("scored", len(rows), "of", len(names), "missing", sorted(names - set(rows))[:5], flush=True)
    np.savez_compressed(out / "scene_scores.npz", paths=np.array(list(rows)), scores=np.stack(list(rows.values())))


if __name__ == "__main__":
    main()

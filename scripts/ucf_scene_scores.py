"""Scene (paper-1 CATA) score for each of 32 segments of every UCF-Crime video that has per-person scores (Kaggle GPU).

Segments and frames come from ucf_features.py (32 equal segments, 16 uniform frames each, so a segment is about the
length of a 5 s window for a 2.5 min video). CATA weights come from the attached kernel dayanandaj/uniguard-cata-rwf
(cata.pt, trained on RWF train only). Output scene_scores.npz: paths [N], scores [N, 32].

  python scripts/kaggle_job.py --user dayanandaj --name ucf-scene --kernels dayanandaj/uniguard-cata-rwf \
     -- scripts/ucf_scene_scores.py --person cache/person/ucf_person.npz   (paths list is read from the repo copy)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ucf_features import ARCHIVES, BASE, SEGMENTS, fetch, read_frames, wanted


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paths", default="configs/ucf_person_paths.json", help="JSON list of the video names to score")
    ap.add_argument("--work", default="/kaggle/temp/ucf")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from scripts.preprocess_rwf import motion_energy
    from src.models.cata import load_cata, score

    names = set(json.loads(Path(a.paths).read_text()))
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    archive = next(p for p in Path("/kaggle/input").rglob("out.zip"))
    zipfile.ZipFile(archive).extract("cata.pt", "/kaggle/temp/w")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_cata("/kaggle/temp/w/cata.pt", device)
    rows, failed = {}, []
    for arch in ARCHIVES:
        zpath = work / arch
        fetch(BASE + arch, zpath)
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                name = Path(member).name
                if name not in names or name in rows:
                    continue
                path = Path(z.extract(member, work / "x"))
                seg = read_frames(path)
                path.unlink()
                if seg is None:
                    failed.append(name)
                    continue
                rows[name] = np.array([score(model, s, motion_energy(s))[0] for s in seg], dtype=np.float32)
                if len(rows) % 50 == 0:
                    print(len(rows), arch, flush=True)
        zpath.unlink()
    missing = sorted(names - set(rows))
    print("scored", len(rows), "failed", failed, "missing", len(missing), flush=True)
    np.savez_compressed(out / "scene_scores.npz", paths=np.array(list(rows)), scores=np.stack(list(rows.values())))


if __name__ == "__main__":
    main()

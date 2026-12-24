"""When the violence model gives a score, how often is that window really violent?

Out-of-fold scores of the RWF-2000 training folder (each clip scored by a fold model that did not train on it). The
table holds only for material like it: half fights by construction, so on a camera that almost never sees a fight a
high score means much less than these counts suggest.

    python scripts/night_reliability.py --out configs/reliability_violence.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OOF = ROOT / "cache/overnight/runs/vcv/out/oof.csv"
EDGES = (0.0, 0.2, 0.49, 0.9, 0.946, 1.0001)


def table(score: np.ndarray, label: np.ndarray, edges: tuple[float, ...] = EDGES) -> list[dict]:
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        at = (score >= low) & (score < high)
        if at.sum():
            out.append({"from": low, "to": min(high, 1.0), "windows": int(at.sum()),
                        "fraction_violent": round(float(label[at].mean()), 3)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with OOF.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    s = np.array([float(r["p"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    result = {"data_source": "RWF-2000 training folder, out-of-fold scores of the VideoMAE fold models "
                             "(5 s clips, half of them fights)", "clips": len(rows), "bands": table(s, y)}
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["bands"]))


if __name__ == "__main__":
    main()

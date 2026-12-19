"""Set the high-accuracy violence thresholds from normal footage of one camera.

Usage: python scripts/calibrate_site.py FOLDER_OF_NORMAL_CLIPS [--budget 0.10]
Runs CATA and the fine-tuned VideoMAE over every window of every clip (no person tracking needed), takes each clip's
"persistent" score (the best score held for two consecutive windows, as the alert rule needs), and sets the Potential
threshold so that at most `budget` of the clips would alert. Needs at least 10 clips of normal activity (no fights).
Writes configs/violence_ensemble_site.json, which run_pipeline.py --high-accuracy uses before the default.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_sweep import threshold_for
from run_pipeline import load_violence
from src.experts.violence_ensemble import with_ensemble

MIN_CLIPS = 10
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def persistent(scores: list[float]) -> float:
    return float(scores[0]) if len(scores) == 1 else float(max(min(a, b) for a, b in zip(scores, scores[1:])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--out", default="configs/violence_ensemble_site.json")
    a = ap.parse_args()
    import torch

    from src.features.videomae import finetuned_scorer

    clips = sorted(p for p in Path(a.folder).rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    if len(clips) < MIN_CLIPS:
        sys.exit(f"error: {len(clips)} clips found; at least {MIN_CLIPS} clips of normal footage are needed to set a threshold.")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    scorer = finetuned_scorer(device)
    per_clip = []
    for i, clip in enumerate(clips):
        v = load_violence(clip, device=device)
        if v is None:
            sys.exit("error: CATA weights are missing (weights/cata_rwf.pt).")
        e = with_ensemble(v, scorer)
        per_clip.append(persistent([e(k)[0] for k in range(len(v.bounds))]))
        print(f"{i + 1}/{len(clips)} {clip.name} {per_clip[-1]:.3f}", flush=True)
    s = np.array(per_clip)
    out = {"data_source": str(a.folder), "n_clips": len(clips), "budget": a.budget,
           "t1_potential": threshold_for(s, a.budget), "t2_critical": max(threshold_for(s, 0.01), threshold_for(s, a.budget))}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

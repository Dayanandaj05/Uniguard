"""What do the fall false alarms on normal surveillance footage have in common?

Scores every tracked person of the cached MEVA keypoints with the strong overnight fall model (which flagged most
of them) and compares flagged with unflagged tracks on simple picture-quality measures. MEVA is used here for
study, so only the cameras listed with --videos are read (the rest stay unseen).

    python scripts/study_fall_false_alarms.py --videos G419 G420 --out outputs/experiments/fall_fp_study.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.windows import window_bounds
from src.person.fall_classifier import track_features
from src.person.pose_rules import load_pose_rules_config


def measures(window: np.ndarray, conf: float) -> dict[str, float]:
    """Picture-quality measures of one person in one window of keypoints (T, 17, 3)."""
    seen = window[..., 2] >= conf
    frames = [f[v, :2] for f, v in zip(window, seen) if v.sum() >= 2]
    heights = [np.ptp(f[:, 1]) for f in frames]
    centres = [f.mean(0) for f in frames]
    scale = max(float(np.median(heights)), 1.0)
    step = [np.linalg.norm(b - a) / scale for a, b in zip(centres, centres[1:])]
    return {"height_px": float(np.median(heights)),
            "visible_joints": float(seen.sum(1)[seen.any(1)].mean()),
            "legs_visible": float(seen[seen.any(1)][:, 13:17].mean()),
            "frames_with_person": float(seen.any(1).mean()),
            "largest_jump_heights": float(max(step, default=0.0))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keypoints", default="cache/alarms/meva")
    ap.add_argument("--model", default="cache/overnight/fall_overnight.joblib")
    ap.add_argument("--videos", nargs="*", help="only files whose name contains one of these")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_pose_rules_config()
    saved = joblib.load(a.model)
    model, threshold = saved["model"], saved["threshold"]
    tracks, used = [], []
    for f in sorted(Path(a.keypoints).glob("*.json")):
        if a.videos and not any(v in f.name for v in a.videos):
            continue
        used.append(f.stem)
        c = json.loads(f.read_text())
        for track in c["tracks"]:
            k = np.asarray(track, dtype=np.float64)
            best = None
            for s, e in window_bounds(c["num_frames"], c["fps"]):
                if hasattr(model, "window_score"):
                    p = model.window_score(k[s:e], c["fps"], cfg)
                else:
                    v = track_features(k[s:e], c["fps"], cfg)
                    p = None if v is None else float(model.predict_proba(v[None])[0, 1])
                if p is not None and (best is None or p > best[0]):
                    best = (p, measures(k[s:e], cfg["conf_min"]))
            if best:  # the window the track would be judged on: its highest score
                tracks.append({"video": f.stem, "score": best[0], "flagged": best[0] >= threshold} | best[1])
    flagged = [t for t in tracks if t["flagged"]]
    rest = [t for t in tracks if not t["flagged"]]
    names = [k for k in tracks[0] if k not in ("video", "score", "flagged")]
    table = {n: {who: {"median": round(float(np.median([t[n] for t in g])), 2),
                       "quartiles": [round(float(q), 2) for q in np.percentile([t[n] for t in g], [25, 75])]}
                 for who, g in (("flagged", flagged), ("not_flagged", rest)) if g} for n in names}
    bands = {}
    for n, edges in (("height_px", [0, 60, 100, 160, 1e9]), ("visible_joints", [0, 9, 12, 15, 18]),
                     ("largest_jump_heights", [0, 0.25, 0.5, 1.0, 1e9])):
        bands[n] = []
        for low, high in zip(edges, edges[1:]):
            g = [t for t in tracks if low <= t[n] < high]
            bands[n].append({"from": low, "below": None if high >= 1e9 else high, "tracks": len(g),
                             "flagged": sum(t["flagged"] for t in g)})
    result = {"data_source": f"MEVA pose keypoints ({a.keypoints}), normal footage, not hand-checked",
              "videos": used, "model": a.model, "threshold": threshold, "tracks": len(tracks),
              "flagged": len(flagged), "measures": table, "by_band": bands}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

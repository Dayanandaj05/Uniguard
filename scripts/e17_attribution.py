"""E17: violence-person attribution against Daya's labels (rule in docs/IMPROVE_PLAN.md, fixed before any label existed).

    python scripts/e17_attribution.py     # needs labels/attribution_rwfval.csv (src/app/label_attribution.py)

A (live): tracks held a third of the window, ranked by Grad-CAM heat in the box x (0.01 + limb movement) (src/fusion/suspect.py).
B (motion): tracks seen in 8+ frames, ranked by mean normalised limb speed.
C (motion + contact): B x (1 + 1 / (1 + d)), d = smallest centre distance to another candidate, in mean body heights.
Each names at most 2 IDs over the clip's first 5 s window. Writes outputs/experiments/<date>_e17_attribution/summary.json.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.fusion.suspect import LIMBS, rank_suspects

LABELS = ROOT / "labels" / "attribution_rwfval.csv"
SIGNALS = ROOT / "cache" / "alarms" / "rwfval"
MANIFEST = ROOT / "cache" / "attribution" / "manifest.csv"
TOP = 2


def movement(kpts: list, boxes: list, seen: list[int]) -> float:
    """Mean limb speed between consecutive frames, divided by box height (the measure used inside rank_suspects)."""
    moves = []
    for a, b in zip(seen, seen[1:]):
        if b - a != 1:
            continue
        k0, k1 = np.asarray(kpts[a]), np.asarray(kpts[b])
        ok = (k0[LIMBS, 2] >= 0.3) & (k1[LIMBS, 2] >= 0.3)
        if ok.any():
            h = max(1.0, boxes[b][3] - boxes[b][1])
            moves.append(float(np.linalg.norm(k1[LIMBS, :2] - k0[LIMBS, :2], axis=1)[ok].mean() / h))
    return float(np.mean(moves)) if moves else 0.0


def motion_rank(sig: dict, start: int, end: int, contact: bool) -> list[str]:
    """Candidates B (contact=False) or C (contact=True)."""
    cand = {}
    for tid, kp, bx in zip(sig["track_ids"], sig["tracks"], sig["boxes"]):
        seen = [i for i in range(start, min(end, len(bx))) if bx[i] is not None]
        if len(seen) >= 8:
            cand[tid] = (movement(kp, bx, seen), bx, seen)
    score = {}
    for tid, (m, bx, seen) in cand.items():
        s = m
        if contact:
            d = np.inf
            for other, (_, ob, _) in cand.items():
                if other == tid:
                    continue
                for i in seen:
                    if ob[i] is None:
                        continue
                    a, b = np.asarray(bx[i]), np.asarray(ob[i])
                    ca, cb = (a[:2] + a[2:]) / 2, (b[:2] + b[2:]) / 2
                    h = max(1.0, ((a[3] - a[1]) + (b[3] - b[1])) / 2)
                    d = min(d, float(np.linalg.norm(ca - cb) / h))
            s = m * (1 + 1 / (1 + d)) if np.isfinite(d) else m
        score[tid] = s
    return [t for t, _ in sorted(score.items(), key=lambda x: -x[1])[:TOP]]


def live_rank(sig: dict, video: Path, start: int, end: int) -> list[str]:
    """Candidate A: exactly what save_evidence does for a violence alert."""
    from run_pipeline import load_violence

    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    violence = load_violence(video, device=device)
    picks, cams = violence.heat(start, end)
    frames = violence.frames(0)
    ranked = rank_suspects(sig, start, start + len(frames), picks, cams, (frames[0].shape[1], frames[0].shape[0]),
                           min_frames=len(frames) // 3)
    return [t for t, _ in ranked[:TOP]]


def measures(named: dict[str, list[str]], truth: dict[str, set[str]]) -> dict:
    keys = list(truth)
    hit1 = [bool(named[k]) and named[k][0] in truth[k] for k in keys]
    bystander = [any(t not in truth[k] for t in named[k]) for k in keys]
    n_named = sum(len(named[k]) for k in keys)
    return {"clips": len(keys), "hit_at_1": float(np.mean(hit1)), "bystander_rate": float(np.mean(bystander)),
            "named_precision": sum(t in truth[k] for k in keys for t in named[k]) / n_named if n_named else None,
            "named_nobody": float(np.mean([not named[k] for k in keys]))}


def main() -> None:
    from src.features.windows import window_bounds

    with open(MANIFEST, newline="") as fh:
        videos = {r["key"]: ROOT / r["video"] for r in csv.DictReader(fh)}
    with open(LABELS, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["unclear"] != "1"]
    truth, named = {}, {"A_live": {}, "B_motion": {}, "C_motion_contact": {}}
    for r in rows:
        sig = json.loads((SIGNALS / f"{r['clip']}.json").read_text())
        start, end = window_bounds(sig["num_frames"], sig["fps"])[0]
        truth[r["key"]] = set(r["involved_ids"].split())
        named["A_live"][r["key"]] = live_rank(sig, videos[r["key"]], start, end)
        named["B_motion"][r["key"]] = motion_rank(sig, start, end, contact=False)
        named["C_motion_contact"][r["key"]] = motion_rank(sig, start, end, contact=True)
    res = {k: measures(v, truth) for k, v in named.items()}
    a = res["A_live"]
    qualify = [k for k in ("B_motion", "C_motion_contact")
               if res[k]["hit_at_1"] >= a["hit_at_1"] + 0.15 and res[k]["bystander_rate"] <= a["bystander_rate"]]
    winner = max(qualify, key=lambda k: (res[k]["hit_at_1"], k == "B_motion")) if qualify else "A_live"
    report = {"data_source": "Daya's labels on our RWF validation fight clips (labels/attribution_rwfval.csv); RWF test not read",
              "labelled_clips_used": len(truth), "dropped_unclear": sum(1 for _ in open(LABELS)) - 1 - len(truth),
              "clips_with_unboxed_fighter": sum(r["fighter_not_boxed"] == "1" for r in rows),
              "results": res, "qualify": qualify, "decision": winner,
              "named": {k: {c: v for c, v in d.items()} for k, d in named.items()},
              "truth": {k: sorted(v) for k, v in truth.items()}}
    out = ROOT / "outputs" / "experiments" / f"{date.today()}_e17_attribution"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("labelled_clips_used", "dropped_unclear", "clips_with_unboxed_fighter",
                                             "results", "qualify", "decision")}, indent=2))


if __name__ == "__main__":
    main()

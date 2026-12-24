"""Could the UCF scene model (CLIP + VideoMAE) do suspicious activity LIVE, one 5 s window at a time?

In training, a UCF video is cut into 32 segments and the head scores each one, so a live window is treated as one
segment. Smallest experiment, training videos only (the UCF test list is not read):

 1. Out-of-fold segment scores: each training video is scored only by the fold heads that did not train on it.
 2. Compare with the live per-person model on the SAME 111 videos neither of them trained on (the person model's
    validation videos; its epoch was chosen on them, which favours it). A video counts as flagged when any segment
    (scene) or any person (person model) passes the threshold, both set to the same false-alarm rate on normals.

    python scripts/night_scene_live.py --out outputs/experiments/2026-12-24_scene_live/oof.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "overnight"))
from calibrate_person_threshold import max_person_score  # noqa: E402
from ucf_mil import CKPT, load  # noqa: E402
from ucf_mil import MIL  # noqa: E402
from src.models.person_crime import PersonCrime  # noqa: E402

BUDGETS = (0.025, 0.05, 0.10)


@torch.no_grad()
def oof_segments(d: dict) -> np.ndarray:
    """[videos, 32] segment logits from the heads of `ucf_mil.py cv` that did not see the video (train videos)."""
    x = torch.from_numpy(d["x"]["both"])
    train = np.flatnonzero(d["split"] == "train")
    states = torch.load(CKPT / "both_topk.pt", map_location="cpu", weights_only=True)
    out, at = np.zeros((len(d["y"]), x.shape[1])), 0
    for seed in (0, 1, 2):  # the order ucf_mil.cv saved them in
        for _, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, d["cls"][train]):
            model = MIL(x.shape[-1], "topk")
            model.load_state_dict(states[at])
            model.eval()
            out[train[held]] += model.out(model.body(x[train[held]]))[..., 0].numpy() / 3
            at += 1
    return out


def person_scores(path: Path, weights: Path) -> dict[str, tuple[float, int]]:
    """{video name: (highest person score, label)} for the person model's validation videos."""
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    model = PersonCrime(len(saved["classes"]))
    model.load_state_dict(saved["state"])
    model.eval()
    p = np.load(path)
    y = p["labels"]
    feats = torch.from_numpy(p["feats"].reshape(len(y), -1, 16, 1280))
    mask = torch.from_numpy(p["mask"].reshape(len(y), -1))
    train = np.flatnonzero(p["split"] == "train")
    _, val = train_test_split(train, test_size=0.2, stratify=y[train], random_state=42)  # as in training
    return {str(p["paths"][i]): (max_person_score(model, feats[i], mask[i]), int(y[i] > 0)) for i in val}


def at_budget(score: np.ndarray, y: np.ndarray, budget: float) -> dict:
    """Recall when at most `budget` of the normal videos are flagged."""
    normal = np.sort(score[y == 0])[::-1]
    t = float(np.nextafter(normal[int(budget * len(normal))], np.inf))
    return {"threshold": t, "recall": float((score[y == 1] >= t).mean()),
            "false_alarm_rate": float((score[y == 0] >= t).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = load()
    seg = oof_segments(d)
    person = person_scores(ROOT / "cache/person/ucf_person.npz", ROOT / "weights/person_crime.pt")
    names = {n: i for i, n in enumerate(d["names"])}
    both = [n for n in person if n in names and d["split"][names[n]] == "train"]
    y = np.array([person[n][1] for n in both])
    scene = 1 / (1 + np.exp(-seg[[names[n] for n in both]].max(1)))
    pers = np.array([person[n][0] for n in both])
    train = np.flatnonzero(d["split"] == "train")
    normal = train[d["y"][train] == 0]
    result = {
        "data_source": "UCF-Crime subset, training videos only: scene heads out-of-fold, person model's validation "
                       "videos",
        "videos": {"normal": int((y == 0).sum()), "suspicious": int((y == 1).sum())},
        "scene_windows": {"auc": float(roc_auc_score(y, scene)),
                          "budgets": {str(b): at_budget(scene, y, b) for b in BUDGETS}},
        "person": {"auc": float(roc_auc_score(y, pers)), "budgets": {str(b): at_budget(pers, y, b) for b in BUDGETS}},
        "all_training_normals_segment_fa": {  # share of single segments of normal videos over each threshold
            str(b): float((1 / (1 + np.exp(-seg[normal])) >= at_budget(scene, y, b)["threshold"]).mean())
            for b in BUDGETS},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

"""Final normal-vs-suspicious person model (chosen by compare_person_models.py), saved as a CANDIDATE.

Result on 17 Dec: rejected (validation recall 0.27 against 0.41 at the live budget).

Trains on the same 80% of the UCF training videos as the six-class model, so their validation recalls are
comparable, then scores the people in the cached tuning and MEVA clips. It is adopted only if its UCF
validation recall at the live false-alarm budget beats the current model's by at least 0.05 (rule fixed
before training). `--adopt` applies that rule and, if it passes, replaces weights/person_crime.pt.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm_signals import Seeking, meva_video
from calibrate_person_threshold import max_person_score
from compare_person_models import VARIANTS, fit
from src.features.windows import window_bounds
from tune_alarms import threshold_at_budget

CANDIDATE = Path("weights/person_binary.pt")
CURRENT = Path("weights/person_crime.pt")
MARGIN = 0.05


def ucf() -> tuple[torch.Tensor, torch.Tensor, np.ndarray, dict[str, np.ndarray]]:
    d = np.load("cache/person/ucf_person.npz")
    y = d["labels"]
    x = torch.from_numpy(d["feats"].reshape(len(y), -1, 16, 1280))
    mask = torch.from_numpy(d["mask"].reshape(len(y), -1))
    train_all = np.flatnonzero(d["split"] == "train")
    train, val = train_test_split(train_all, test_size=0.2, stratify=y[train_all], random_state=42)
    return x, mask, y, {"train": train, "val": val, "test": np.flatnonzero(d["split"] == "test")}


def score_clips(weights: Path) -> None:
    """People scores for the cached tracks, written next to (not over) the six-class ones."""
    backbone = None
    for which in ("tuning", "meva"):
        out = Path("cache/alarms") / f"{which}_person_binary"
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted(Path("cache/alarms", which).glob("*.json")):
            target = out / f.name
            if target.is_file():
                continue
            c = json.loads(f.read_text())
            video = (next(Path("cache/distress/clips").rglob(f"{f.stem}.*")) if which == "tuning"
                     else meva_video(json.loads(Path("cache/normal/tracks", f.name).read_text())["path"]))
            expert = Seeking(video, c, weights=weights, backbone=backbone)
            backbone = expert.backbone
            people = [{t: [r["class"], r["p"]] for t, r in expert(s, e).items()}
                      for s, e in window_bounds(c["num_frames"], c["fps"])]
            target.write_text(json.dumps(c | {"people": people}))
            print(which, f.stem, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adopt", action="store_true")
    a = ap.parse_args()
    x, mask, y, split = ucf()
    if not CANDIDATE.is_file():
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = fit(x, mask, y, split["train"], VARIANTS["binary_top8"], 42, device).cpu()
        torch.save({"state": model.state_dict(), "classes": ["Normal", "Suspicious"], "threshold": 0.5},
                   CANDIDATE)
    score_clips(CANDIDATE)
    clips = [json.loads(f.read_text()) for f in sorted(Path("cache/alarms/tuning_person_binary").glob("*.json"))]
    normal = np.array([max((p for w in c["people"] for _, p in w.values()), default=0.0)
                       for c in clips if c["label"] == 0])
    t = threshold_at_budget(normal, 0.0)
    saved = torch.load(CANDIDATE, map_location="cpu", weights_only=True)
    from src.models.person_crime import PersonCrime

    model = PersonCrime(2)
    model.load_state_dict(saved["state"])
    model.eval()
    result: dict = {"data_source": "UCF-Crime per-person crops; distress tuning normals set the threshold",
                    "threshold": t, "normal_clip_rate": float((normal >= t).mean())}
    for name in ("val", "test"):
        ids = split[name]
        hit = np.array([max_person_score(model, x[i], mask[i]) >= t for i in ids])
        result[name] = {"videos": len(ids), "recall": float(hit[y[ids] > 0].mean()),
                        "false_alarm_rate": float(hit[y[ids] == 0].mean())}
    before = json.loads(Path("outputs/results/alarm_tuning.json").read_text())["suspicious"]["after"]["ucf_val"]
    result["current_val"] = before
    result["adopted"] = bool(a.adopt and result["val"]["recall"] >= before["recall"] + MARGIN)
    result["note"] = "the UCF test list had already been scored with the six-class model"
    Path("outputs/results/person_binary.json").write_text(json.dumps(result, indent=2))
    torch.save(saved | {"threshold": t}, CANDIDATE)
    if result["adopted"]:
        shutil.copy(CURRENT, "weights/person_crime_6class.pt")
        shutil.copy(CANDIDATE, CURRENT)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

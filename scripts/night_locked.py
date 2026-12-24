"""Score the LOCKED sets once, with the frozen system (docs/build/PREREG_NIGHT.md).

    python scripts/night_locked.py falls       --data DIR --fall-model PATH --out DIR/locked_falls.json
    python scripts/night_locked.py violence    --data DIR --out DIR/locked_violence.json
    python scripts/night_locked.py suspicious  --data DIR --out DIR/locked_shop.json
    python scripts/night_locked.py fall-alarms --data DIR --fall-model PATH --out DIR/locked_fall_alarms.json

Models and thresholds are the app's (configs/demo_new.yaml; `--fall-model` is the newly trained one, scored beside
the live one). A clip counts as flagged when any of its 5 s windows reaches the threshold, as the app would alert.
Nothing here trains or tunes. Each --out is refused if it exists, so a set is not scored twice by accident.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.features.windows import window_bounds  # noqa: E402
from src.person.fall_classifier import load_fall_model, track_features  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

CONFIG = yaml.safe_load((ROOT / "configs/demo_new.yaml").read_text())
TH = CONFIG["thresholds"]
MERGE_S = 30.0


def rates(y: np.ndarray, hit: np.ndarray, groups: np.ndarray | None = None) -> dict[str, Any]:
    """Recall and false-alarm rate with 95% bootstrap intervals (over `groups` where given, else over clips)."""
    groups = np.arange(len(y)) if groups is None else groups
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    rng = np.random.default_rng(42)
    boot: dict[str, list[float]] = {"recall": [], "false_alarm_rate": [], "accuracy": []}
    for _ in range(2000):
        i = np.concatenate([members[j] for j in rng.integers(0, len(ids), len(ids))])
        if (y[i] == 1).any() and (y[i] == 0).any():
            boot["recall"].append(hit[i][y[i] == 1].mean())
            boot["false_alarm_rate"].append(hit[i][y[i] == 0].mean())
            boot["accuracy"].append((hit[i] == y[i]).mean())
    out = {"clips": len(y), "positive": int(y.sum()), "negative": int((1 - y).sum()),
           "recall": float(hit[y == 1].mean()), "false_alarm_rate": float(hit[y == 0].mean()),
           "accuracy": float((hit == y).mean())}
    for k, v in boot.items():
        if v:
            out[f"{k}_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


def read(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, float(fps)


# ---------------------------------------------------------------- falls (keypoints from scripts/night_keypoints.py)

def window_probabilities(saved: dict, tracks: np.ndarray, fps: float, cfg: dict) -> list[tuple[float, float]]:
    """(window end in seconds, fall probability) for every track and window, as the app scores them."""
    out = []
    frames = tracks.shape[1]
    for track in tracks:
        for s, e in window_bounds(frames, fps) if frames else []:
            w = track[s:e]
            if not (w[..., 2] > 0).any():
                continue
            if hasattr(saved["model"], "window_score"):
                p = saved["model"].window_score(w, fps, cfg)
            else:
                f = track_features(w, fps, cfg)
                p = None if f is None else float(saved["model"].predict_proba(f[None])[0, 1])
            if p is not None:
                out.append((e / fps, p))
    return out


def fall_models(new: Path) -> dict[str, dict]:
    live = dict(load_fall_model(ROOT / CONFIG["weights"]["fall"]), threshold=TH["fall"])
    return {"live": live, "new": load_fall_model(new)}


def falls(data: Path, model: Path) -> dict:
    marks: dict[str, list] = {}
    with (ROOT / "cache/omnifall/OOPS.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            marks.setdefault(r["path"], []).append(r["label"])
    cfg = load_pose_rules_config()
    models = fall_models(model)
    y, scores, names = [], {k: [] for k in models}, []
    for f in sorted(data.glob("*.npz")):
        d = np.load(f)
        name = str(d["name"])
        if name not in marks:
            continue
        tracks, fps = d["tracks"].astype(np.float32), float(d["fps"])
        y.append(int("1" in marks[name]))
        names.append(name)
        for k, saved in models.items():
            scores[k].append(max((p for _, p in window_probabilities(saved, tracks, fps, cfg)), default=0.0))
    y = np.array(y)
    return {"data_source": "OOPS-Fall (OmniFall of-itw), genuine accidents, handheld video; CC BY-NC-SA 4.0",
            "videos": len(y), "unmatched_names": len(marks) - len(y),
            "models": {k: dict(rates(y, (np.array(scores[k]) >= saved["threshold"]).astype(int)),
                               threshold=saved["threshold"]) for k, saved in models.items()}}


def fall_alarms(data: Path, model: Path) -> dict:
    cfg = load_pose_rules_config()
    models = fall_models(model)
    counts, hours, per_video = {k: 0 for k in models}, 0.0, []
    for f in sorted(data.glob("*.npz")):
        d = np.load(f)
        tracks, fps = d["tracks"].astype(np.float32), float(d["fps"])
        hours += tracks.shape[1] / fps / 3600
        row = {"video": str(d["name"])}
        for k, saved in models.items():
            last, n = None, 0
            for end, p in sorted(window_probabilities(saved, tracks, fps, cfg)):
                if p >= saved["threshold"]:
                    n += last is None or end - last >= MERGE_S
                    last = end
            counts[k] += n
            row[k] = n
        per_video.append(row)
    return {"data_source": "MEVA normal footage, cameras never used before (CC BY 4.0); not hand-checked",
            "hours": hours, "videos": len(per_video), "incidents": counts,
            "per_hour": {k: round(v / hours, 2) for k, v in counts.items()}, "per_video": per_video}


# ---------------------------------------------------------------- violence

def violence(data: Path) -> dict:
    import torch

    from src.experts.violence_videomae import VideoMAEScorer, window_indices
    from src.models.cata import load_cata
    from src.models.cata import score as cata_score
    from src.features.runtime import to_rgb224
    from src.features.windows import sample_indices
    from src.features.runtime import motion_energy

    vmae = VideoMAEScorer(ROOT / CONFIG["weights"]["violence"], "mps" if torch.backends.mps.is_available() else "cpu")
    cata = load_cata(ROOT / CONFIG["fallback"]["weights"], "cpu")
    files = sorted(p for p in data.rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mpeg", ".mpg", ".mov"))
    y, a, b, names, failed = [], [], [], [], []
    for i, path in enumerate(files):
        kind = path.parent.name.lower()
        if kind not in ("fight", "nofight"):
            continue
        frames, fps = read(path)
        if not frames:
            failed.append(path.name)
            continue
        best_a, best_b = 0.0, 0.0
        for s, e in window_bounds(len(frames), fps):
            w = frames[s:e]
            best_a = max(best_a, float(vmae([w[j] for j in window_indices(len(w))])[0]))
            rgb = np.stack([to_rgb224(w[j]) for j in sample_indices(len(w))])
            out = cata_score(cata, rgb, motion_energy(rgb))
            best_b = max(best_b, float(out[0] if isinstance(out, tuple) else out))
        y.append(int(kind == "fight"))
        a.append(best_a)
        b.append(best_b)
        names.append(path.name)
        if i % 50 == 0:
            print(i, "of", len(files), flush=True)
    y, a, b = np.array(y), np.array(a), np.array(b)
    from night_reliability import table

    out = {"data_source": "Surveillance Camera Fight Dataset (Akti et al. 2019), 2 s CCTV clips; MIT",
           "failed": failed, "models": {}}
    for name, score, low, high in (("VideoMAE (demo-new)", a, TH["violence_potential"], TH["violence_critical"]),
                                   ("CATA (fallback)", b, CONFIG["fallback"]["violence_potential"],
                                    CONFIG["fallback"]["violence_critical"])):
        from sklearn.metrics import roc_auc_score

        out["models"][name] = {"auc": float(roc_auc_score(y, score)),
                               "potential": dict(rates(y, (score >= low).astype(int)), threshold=low),
                               "critical": dict(rates(y, (score >= high).astype(int)), threshold=high),
                               "reliability": table(score, y)}
    out["scores"] = [{"clip": n, "label": int(t), "videomae": round(float(p), 4), "cata": round(float(q), 4)}
                     for n, t, p, q in zip(names, y, a, b)]
    return out


# ---------------------------------------------------------------- suspicious (shop)

def suspicious(data: Path) -> dict:
    import torch

    from src.experts.scene_live import FileScene
    from src.experts.suspicious import SuspiciousExpert
    from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    detector = yolo_pose_detector(ROOT / CONFIG["weights"]["pose"], device)
    scene_config = yaml.safe_load((ROOT / "configs/demo_scene.yaml").read_text())
    scene = FileScene("", scene_config["weights"]["suspicious"], device)
    files = sorted(p for p in data.rglob("*") if p.suffix.lower() in (".mp4", ".avi"))
    y, person, whole, names, failed = [], [], [], [], []
    expert = None
    for i, path in enumerate(files):
        kind = path.parent.name.lower()
        if not (kind.startswith("normal") or kind.startswith("shoplift")):
            continue
        try:
            tracked = track_video(path, detector, deepsort_tracker())
        except ValueError:
            failed.append(path.name)
            continue
        if expert is None:
            expert = SuspiciousExpert(path, tracked, ROOT / CONFIG["weights"]["suspicious"], device=device)
        expert.video, expert.tracked, scene.video = path, tracked, path
        best_p, best_s = 0.0, 0.0
        for s, e in window_bounds(tracked["num_frames"], tracked["fps"]):
            best_p = max(best_p, max((r["p"] for r in expert(s, e).values()), default=0.0))
            best_s = max(best_s, max((r["p"] for r in scene(s, e).values()), default=0.0))
        y.append(int(kind.startswith("shoplift")))
        person.append(best_p)
        whole.append(best_s)
        names.append(path.name)
        if i % 20 == 0:
            print(i, "of", len(files), flush=True)
    y, person, whole = np.array(y), np.array(person), np.array(whole)
    from sklearn.metrics import roc_auc_score

    out = {"data_source": "MNNIT Shoplifting Dataset 2022 (staged; CC BY 4.0)", "failed": failed, "models": {}}
    for name, score, t in (("per-person (live)", person, TH["suspicious"]),
                           ("scene (optional)", whole, scene_config["thresholds"]["suspicious"])):
        out["models"][name] = dict(rates(y, (score >= t).astype(int)), auc=float(roc_auc_score(y, score)), threshold=t)
    out["scores"] = [{"clip": n, "label": int(t), "person": round(float(p), 4), "scene": round(float(s), 4)}
                     for n, t, p, s in zip(names, y, person, whole)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["falls", "fall-alarms", "violence", "suspicious"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--fall-model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists: this set has been scored. It is scored once.")
    data = Path(a.data)
    result = (falls(data, Path(a.fall_model)) if a.what == "falls" else
              fall_alarms(data, Path(a.fall_model)) if a.what == "fall-alarms" else
              violence(data) if a.what == "violence" else suspicious(data))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("scores", "per_video")}, indent=1))


if __name__ == "__main__":
    main()

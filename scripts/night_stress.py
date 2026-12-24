"""Where do the models break? The same labelled clips, damaged in controlled ways (stress test, not accuracy).

    python scripts/night_stress.py violence --out DIR/stress_violence.json
    python scripts/night_stress.py falls --fall-model PATH --out DIR/stress_falls.json

violence: 60 RWF-2000 clips from the training folder (every k-th of our validation list, both classes). Each is scored
          by the cross-validation fold model that did NOT train on it, so the clean figure is honest.
falls:    60 staged clips (GMDCSA24 subjects 2 and 3, UR Fall), 30 with a fall. The fall model learned from clips of
          these sets, so read the CHANGE from the clean row, not the level.
The damaged video is SYNTHETIC: it is used here to find breaking points only, never to train or to quote accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def dark(f, rng, i):
    return (255 * (f / 255.0) ** 1.6 * 0.25).astype(np.uint8)


def noise(f, rng, i):
    return np.clip(f + rng.normal(0, 25, f.shape), 0, 255).astype(np.uint8)


def blur(f, rng, i):
    k = max(3, (min(f.shape[:2]) // 60) | 1)
    return cv2.GaussianBlur(f, (k, k), 0)


def compressed(f, rng, i):
    return cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 10])[1], 1)


def small_people(f, rng, i):
    """The same scene from about twice as far: half size on a grey surround."""
    h, w = f.shape[:2]
    out = np.full_like(f, 114)
    s = cv2.resize(f, (w // 2, h // 2))
    out[h // 4:h // 4 + h // 2, w // 4:w // 4 + w // 2] = s
    return out


def shake(f, rng, i):
    h, w = f.shape[:2]
    m = np.float32([[1, 0, rng.normal(0, 0.02) * w], [0, 1, rng.normal(0, 0.02) * h]])
    return cv2.warpAffine(f, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


CONDITIONS = {"clean": None, "dark": dark, "noisy": noise, "blurred": blur, "compressed": compressed,
              "small_people": small_people, "shaky": shake, "5_fps": None}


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


def damaged(frames: list[np.ndarray], fps: float, condition: str, seed: int) -> tuple[list[np.ndarray], float]:
    rng = np.random.default_rng(seed)
    if condition == "5_fps":
        step = max(1, int(round(fps / 5.0)))
        return frames[::step], fps / step
    change = CONDITIONS[condition]
    return (frames if change is None else [change(f, rng, i) for i, f in enumerate(frames)]), fps


def summarise(rows: dict[str, list[tuple[int, float]]], threshold: float) -> dict:
    out = {}
    for name, pairs in rows.items():
        y, s = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        out[name] = {"recall": float((s[y == 1] >= threshold).mean()),
                     "false_alarm_rate": float((s[y == 0] >= threshold).mean()),
                     "mean_score_positive": float(s[y == 1].mean()), "mean_score_negative": float(s[y == 0].mean())}
    return out


def violence() -> dict:
    import torch

    from src.experts.violence_videomae import VideoMAEScorer, window_indices

    runs = ROOT / "cache/overnight/runs/vcv/out"
    with (runs / "oof.csv").open(newline="") as fh:
        fold = {r["name"]: (int(r["fold"]), int(r["label"])) for r in csv.DictReader(fh)}
    clips = sorted(p for p in (ROOT / "cache/pack_val/rwf_val_clips").rglob("*.avi")
                   if f"train/{p.parent.name}/{p.name}" in fold)
    chosen = []
    for label in ("Fight", "NonFight"):
        of = [p for p in clips if p.parent.name == label]
        chosen += of[::max(1, len(of) // 30)][:30]
    threshold = json.loads((ROOT / "weights/overnight/violence/cv.json").read_text())["threshold"]
    rows = {c: [] for c in CONDITIONS}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for k in sorted({fold[f"train/{p.parent.name}/{p.name}"][0] for p in chosen}):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "final.pt").symlink_to(runs / f"fold{k}.pt")
            (Path(tmp) / "cv.json").symlink_to(ROOT / "weights/overnight/violence/cv.json")
            scorer = VideoMAEScorer(tmp, device)
            for n, p in enumerate(chosen):
                key = f"train/{p.parent.name}/{p.name}"
                if fold[key][0] != k:
                    continue
                frames, fps = read(p)
                for condition in CONDITIONS:
                    changed, _ = damaged(frames, fps, condition, n)
                    prob = scorer([changed[i] for i in window_indices(len(changed))])[0]
                    rows[condition].append((fold[key][1], float(prob)))
        print("fold", k, "done", flush=True)
    return {"data_source": "RWF-2000 training-folder clips (our validation list), fold model that did not train on each; "
                           "damaged copies are synthetic", "clips": len(chosen), "threshold": threshold,
            "conditions": summarise(rows, threshold)}


def falls(model_path: Path) -> dict:
    from src.features.windows import window_bounds
    from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector
    from src.person.fall_classifier import load_fall_model, track_features
    from src.person.pose_rules import load_pose_rules_config

    cfg = load_pose_rules_config()
    saved = load_fall_model(model_path)
    with (ROOT / "cache/distress/clips/manifest.csv").open(newline="") as fh:
        rows_in = [r for r in csv.DictReader(fh) if r["split"] == "tuning"]
    chosen = []
    for label in ("1", "0"):
        of = [r for r in rows_in if r["label"] == label]
        chosen += of[::max(1, len(of) // 30)][:30]
    detector = yolo_pose_detector(ROOT / "weights/yolov8n-pose.pt", "mps")

    def score(tracked: dict) -> float:
        best = 0.0
        for kpts in tracked["tracks"]:
            for s, e in window_bounds(tracked["num_frames"], tracked["fps"]):
                w = np.asarray(kpts)[s:e]
                if hasattr(saved["model"], "window_score"):
                    p = saved["model"].window_score(w, tracked["fps"], cfg)
                else:
                    f = track_features(w, tracked["fps"], cfg)
                    p = None if f is None else float(saved["model"].predict_proba(f[None])[0, 1])
                best = max(best, p or 0.0)
        return best

    rows = {c: [] for c in CONDITIONS}
    kept = ROOT / "cache/night/stress_tracks"  # tracking is the slow part; another model reuses it
    kept.mkdir(parents=True, exist_ok=True)
    for n, r in enumerate(chosen):
        frames = None
        for condition in CONDITIONS:
            store = kept / f"{Path(r['clip']).stem}_{condition}.npz"
            if store.is_file():
                d = np.load(store)
                rows[condition].append((int(r["label"]), score({"tracks": list(d["tracks"]), "fps": float(d["fps"]),
                                                                "num_frames": int(d["num_frames"])})))
                continue
            if frames is None:
                frames, fps = read(ROOT / "cache/distress/clips" / r["clip"])
            changed, new_fps = damaged(frames, fps, condition, n)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "clip.avi"
                h, w = changed[0].shape[:2]
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), new_fps, (w, h))
                for f in changed:
                    writer.write(f)
                writer.release()
                tracked = track_video(path, detector, deepsort_tracker())
            shape = (0, tracked["num_frames"], 17, 3)
            np.savez_compressed(store, tracks=np.stack(tracked["tracks"]) if tracked["tracks"] else np.zeros(shape),
                                fps=tracked["fps"], num_frames=tracked["num_frames"])
            rows[condition].append((int(r["label"]), score(tracked)))
        if n % 10 == 0:
            print(n, "of", len(chosen), flush=True)
    return {"data_source": "GMDCSA24 subjects 2-3 and UR Fall (staged; the model learned from these sets); damaged "
                           "copies are synthetic", "clips": len(chosen), "model": model_path.name,
            "threshold": saved["threshold"], "conditions": summarise(rows, saved["threshold"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["violence", "falls"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--fall-model", default="cache/demo_models/fall_classifier.joblib")
    a = ap.parse_args()
    result = violence() if a.what == "violence" else falls(Path(a.fall_model))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["conditions"], indent=1))


if __name__ == "__main__":
    main()

"""E8: does a tracker that keeps one identity through a fall improve the fall classifier?

    python scripts/e8_tracker.py cache       # one pass: detections + appearance features of the 230 clips (slow)
    python scripts/e8_tracker.py evaluate    # replays DeepSORT settings on the cache (fast)

Observation (cache/distress_keypoints): on single-actor fall clips only 17-33% keep one track (mean 2.5-2.7 tracks);
on normal clips the longest track covers all detected frames. A lying person's box looks nothing like the standing
one, so DeepSORT's IoU and appearance gates drop the track. The fall classifier reads one track at a time, so a
split track can hide the fall. Settings are replayed on identical detections, so only the association changes.

Metrics per setting: tracks per clip (falls, normals), and the live fall protocol (leave-one-subject-out forest,
pooled recall at 5% false alarms, AUC) on the re-tracked clips. Writes outputs/experiments/<date>_e8_tracker/summary.json.

Adoption rule (docs/IMPROVE_PLAN.md, fixed before results): a setting replaces the live one if mean tracks per fall
clip falls by at least 25%, mean tracks per normal clip does not rise by more than 5%, recall at 5% false alarms
does not fall, and AUC does not fall.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e7_pose_models import CLIPS, baseline_files, loso_scores, recall_at_fpr

CACHE = Path("cache/e8_tracker")
# name -> DeepSort keyword arguments (the first is the live setting)
SETTINGS = {
    "live": {},
    "age90": {"max_age": 90},
    "age90_iou": {"max_age": 90, "max_iou_distance": 0.9},
    "age90_iou_cos": {"max_age": 90, "max_iou_distance": 0.9, "max_cosine_distance": 0.4},
    "age150_iou_cos": {"max_age": 150, "max_iou_distance": 0.95, "max_cosine_distance": 0.5},
    "age90_cos": {"max_age": 90, "max_cosine_distance": 0.4},
}
LIVE = {"max_age": 30, "n_init": 3, "embedder": "mobilenet", "half": False}


def build_cache(weights: str = "weights/yolov8n-pose.pt", cache: Path = CACHE) -> None:
    """Run a pose detector and DeepSORT's appearance network once per clip; save what association needs."""
    import cv2
    import torch

    from src.frontend.tracks import deepsort_tracker, yolo_pose_detector

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    detector = yolo_pose_detector(weights, device)
    tracker = deepsort_tracker()
    cache.mkdir(parents=True, exist_ok=True)
    files = baseline_files()
    for n, f in enumerate(files, 1):
        meta = json.loads(f.read_text())
        target = cache / f"{f.parent.name}__{f.stem}.npz"
        if target.is_file():
            continue
        cap = cv2.VideoCapture(str(CLIPS / meta["path"]))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        dets_all, embeds_all, size, frames = [], [], (0, 0), 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size = (frame.shape[1], frame.shape[0])
            dets = list(detector(frame))
            raw = [(b, s, "person") for b, s, _ in dets]
            valid = [d for d in raw if d[0][2] > 0 and d[0][3] > 0]  # the filter DeepSORT applies itself
            crops = tracker.crop_bb(frame, valid)[0]
            emb = tracker.embedder.predict(crops) if crops else []
            kept = [(b, s, k) for (b, s, k), r in zip(dets, raw) if r[0][2] > 0 and r[0][3] > 0]
            dets_all.append([(b, s, np.asarray(k, np.float32)) for b, s, k in kept])
            embeds_all.append(np.asarray(emb, np.float16).reshape(len(kept), -1) if kept else np.zeros((0, 1280), np.float16))
            frames += 1
        cap.release()
        np.savez_compressed(
            target, fps=fps, frames=frames, size=np.array(size), label=meta["label"], path=meta["path"],
            counts=np.array([len(d) for d in dets_all]),
            boxes=np.array([b for d in dets_all for b, _, _ in d], np.float32).reshape(-1, 4),
            scores=np.array([s for d in dets_all for _, s, _ in d], np.float32),
            kpts=np.array([k for d in dets_all for _, _, k in d], np.float32).reshape(-1, 17, 3),
            embeds=np.concatenate(embeds_all) if any(len(e) for e in embeds_all) else np.zeros((0, 1280), np.float16))
        print(f"{n}/{len(files)} {meta['path']} ({frames} frames)", flush=True)


def retrack(z: "np.lib.npyio.NpzFile", params: dict) -> dict:
    """The `track_video` result for one cached clip under DeepSORT `params` (same filters as the live code)."""
    from deep_sort_realtime.deepsort_tracker import DeepSort

    from src.frontend.tracks import _ensure_pkg_resources

    _ensure_pkg_resources()
    tracker = DeepSort(**(LIVE | params))
    counts, at = z["counts"], 0
    seen: dict[str, dict[int, tuple[list[float], np.ndarray]]] = {}
    confirmed: set[str] = set()
    for i, c in enumerate(counts):
        sl = slice(at, at + int(c))
        at += int(c)
        raw = [([float(b[0]), float(b[1]), float(b[2]), float(b[3])], float(s), "person")
               for b, s in zip(z["boxes"][sl], z["scores"][sl])]
        tracks = tracker.update_tracks(raw, embeds=[e.astype(np.float32) for e in z["embeds"][sl]],
                                       others=list(z["kpts"][sl]))
        for t in tracks:
            if t.time_since_update != 0:
                continue
            kpts = t.get_det_supplementary()
            if kpts is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in t.to_ltrb(orig=True))
            seen.setdefault(str(t.track_id), {})[i] = ([x1, y1, x2, y2], np.asarray(kpts, dtype=np.float32))
            if t.is_confirmed():
                confirmed.add(str(t.track_id))
    n = int(z["frames"])
    ids, keypoints, boxes = [], [], []
    for tid, frames in seen.items():
        if tid not in confirmed:
            continue
        arr = np.zeros((n, 17, 3), dtype=np.float32)
        box: list = [None] * n
        for i, (b, k) in frames.items():
            arr[i], box[i] = k, b
        ids.append(tid)
        keypoints.append(arr)
        boxes.append(box)
    return {"fps": float(z["fps"]), "num_frames": n, "track_ids": ids, "tracks": [np.round(t, 3).tolist() for t in keypoints],
            "boxes": boxes, "path": str(z["path"]), "label": int(z["label"])}


def evaluate(cache: Path = CACHE, settings: dict | None = None, tag: str = "e8_tracker") -> dict:
    from sklearn.metrics import roc_auc_score

    from src.person.pose_rules import load_pose_rules_config

    cfg = load_pose_rules_config()
    files = sorted(cache.glob("*.npz"))
    settings = settings or SETTINGS
    if len(files) < len(baseline_files()):
        sys.exit(f"cache incomplete: {len(files)}/{len(baseline_files())} clips; run `cache` first")
    report: dict = {"data_source": "UR Fall + GMDCSA24 distress clips (230, leave one subject out); same detections for "
                                   "every setting", "settings": {}}
    for name, params in settings.items():
        t0 = time.time()
        clips = [retrack(np.load(f), params) for f in files]
        oof, y = loso_scores(clips, cfg)
        tracks = np.array([len(c["track_ids"]) for c in clips])
        report["settings"][name] = {
            "params": params, "tracks_per_fall_clip": float(tracks[y == 1].mean()),
            "tracks_per_normal_clip": float(tracks[y == 0].mean()),
            "fall_clips_with_one_track": float((tracks[y == 1] == 1).mean()),
            "auc": float(roc_auc_score(y, oof)), "recall_at_5pct_fpr": recall_at_fpr(oof, y),
            "recall_at_10pct_fpr": recall_at_fpr(oof, y, 0.10), "seconds": round(time.time() - t0, 1)}
        print(name, json.dumps(report["settings"][name]), flush=True)
    live = report["settings"]["live"]
    for name, e in report["settings"].items():
        if name == "live":
            continue
        e["adopt"] = bool(e["tracks_per_fall_clip"] <= 0.75 * live["tracks_per_fall_clip"]
                          and e["tracks_per_normal_clip"] <= 1.05 * live["tracks_per_normal_clip"]
                          and e["recall_at_5pct_fpr"] >= live["recall_at_5pct_fpr"] and e["auc"] >= live["auc"])
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cache", "evaluate"])
    build_cache() if ap.parse_args().cmd == "cache" else evaluate()


if __name__ == "__main__":
    main()

"""E10: yolov8m-pose for the fall module, with the MEVA false-alarm gate (follow-through of E7).

    python scripts/e10_fall_v8m.py cache    # yolov8m detections + appearance features of the 230 distress clips
    python scripts/e10_fall_v8m.py meva     # re-track the 8 MEVA normal videos with yolov8m under both tracker settings
    python scripts/e10_fall_v8m.py finish   # classifier, thresholds, MEVA replay, rule verdicts

Plan and rule (fixed before any result): docs/IMPROVE_PLAN.md, E10. Writes outputs/experiments/<date>_e10_fall_v8m/
and, only if the rule passes, cache/fall/fall_classifier_v8m.joblib for `run_pipeline.py --fall-model`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e8_tracker
from e7_pose_models import loso_scores, recall_at_fpr
from budget_sweep import threshold_for

WEIGHTS = "weights/yolov8m-pose.pt"
CACHE = Path("cache/e10_v8m")
MEVA_OUT = Path("cache/e10_meva")
SETTINGS = {"live": {}, "age90_iou_cos": e8_tracker.SETTINGS["age90_iou_cos"]}
BASELINE_RECALL_10 = 0.5229357798165137  # live yolov8n classifier, E7 baseline (same protocol)
TRACKER_EXTRA_RECALL, MEVA_SLACK = 0.03, 1


def track_multi(video: Path, detector, params: dict[str, dict]) -> dict[str, dict]:
    """One detection and appearance pass, several DeepSORT settings: {setting: track_video-style result}."""
    import cv2
    from deep_sort_realtime.deepsort_tracker import DeepSort

    from src.frontend.tracks import _ensure_pkg_resources, deepsort_tracker, to_json

    _ensure_pkg_resources()
    first = deepsort_tracker()  # the live tracker (appearance network on MPS) is also the feature source
    trackers = {name: (first if not p else DeepSort(**(e8_tracker.LIVE | p | {"embedder": None})))
                for name, p in params.items()}
    seen = {n: {} for n in trackers}
    confirmed = {n: set() for n in trackers}
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = list(detector(frame))
        raw = [(b, s, "person") for b, s, _ in dets]
        valid = [d for d in raw if d[0][2] > 0 and d[0][3] > 0]
        crops = first.crop_bb(frame, valid)[0]
        embeds = first.embedder.predict(crops) if crops else []
        others = [k for (b, s, k) in dets if b[2] > 0 and b[3] > 0]
        for name, tr in trackers.items():
            for t in tr.update_tracks(raw, embeds=embeds, others=others):
                if t.time_since_update != 0:
                    continue
                kp = t.get_det_supplementary()
                if kp is None:
                    continue
                x1, y1, x2, y2 = (float(v) for v in t.to_ltrb(orig=True))
                seen[name].setdefault(str(t.track_id), {})[n] = ([x1, y1, x2, y2], np.asarray(kp, np.float32))
                if t.is_confirmed():
                    confirmed[name].add(str(t.track_id))
        n += 1
    cap.release()
    out = {}
    for name in trackers:
        ids, kps, boxes = [], [], []
        for tid, frames in seen[name].items():
            if tid not in confirmed[name]:
                continue
            arr = np.zeros((n, 17, 3), np.float32)
            box: list = [None] * n
            for i, (b, k) in frames.items():
                arr[i], box[i] = k, b
            ids.append(tid), kps.append(arr), boxes.append(box)
        out[name] = to_json({"fps": fps, "num_frames": n, "track_ids": ids, "tracks": kps, "boxes": boxes}, path=str(video))
    return out


def meva() -> None:
    """Track every MEVA video once for both settings (resumable per video)."""
    import torch

    from alarm_signals import meva_video
    from src.frontend.tracks import yolo_pose_detector

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    detector = yolo_pose_detector(WEIGHTS, device)
    for name in SETTINGS:
        (MEVA_OUT / name).mkdir(parents=True, exist_ok=True)
    for f in sorted(Path("cache/normal/tracks").glob("*.json")):
        if all((MEVA_OUT / n / f.name).is_file() for n in SETTINGS):
            continue
        t0 = time.time()
        video = meva_video(json.loads(f.read_text())["path"])
        for name, result in track_multi(video, detector, SETTINGS).items():
            (MEVA_OUT / name / f.name).write_text(json.dumps(result))
        print(f"{f.stem} done in {time.time() - t0:.0f}s", flush=True)


def fall_alerts(tracked: dict, fall_model: dict) -> int:
    """Fall alerts the real alert code raises on one tracked clip (violence and suspicious modules switched off)."""
    from run_pipeline import alert_config
    from src.app.pipeline import analyse

    r = analyse(tracked, violence=None, alert_cfg=alert_config(), fall_model=fall_model)
    return sum(a["module"] == "Distress" and a.get("category") == "fall" for a in r["alerts"])


def finish() -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score

    from src.person.fall_classifier import clip_features
    from src.person.pose_rules import load_pose_rules_config

    cfg = load_pose_rules_config()
    files = sorted(CACHE.glob("*.npz"))
    if len(files) < len(e8_tracker.baseline_files()) or not all(len(list((MEVA_OUT / n).glob("*.json"))) == 8 for n in SETTINGS):
        sys.exit("run `cache` and `meva` first")
    presets = json.loads(Path("configs/alert_presets.json").read_text())
    live = joblib.load("cache/fall/fall_classifier.joblib")
    base_meva = sum(fall_alerts(json.loads(f.read_text()), dict(live, threshold=presets["standard"]["fall"]))
                    for f in sorted(Path("cache/alarms/meva").glob("*.json")))
    report: dict = {"data_source": "UR Fall + GMDCSA24 distress clips (230, leave one subject out); MEVA normal footage "
                                   "(8 videos, 0.67 h, not hand-checked)",
                    "rule": {"B": f"MEVA fall alerts <= live ({base_meva}) + {MEVA_SLACK}",
                             "C": f"recall at 10% >= {BASELINE_RECALL_10:.3f}",
                             "tracker_extra_recall_at_5pct": TRACKER_EXTRA_RECALL},
                    "live_meva_fall_alerts": base_meva, "settings": {}}
    models = {}
    for name, params in SETTINGS.items():
        clips = [e8_tracker.retrack(np.load(f), params) for f in files]
        oof, y = loso_scores(clips, cfg)
        thr = {k: threshold_for(oof[y == 0], b) for k, b in (("standard", 0.10), ("strict", 0.05))}
        usable = [clip_features(c, cfg) for c in clips]
        fit = [i for i in range(len(clips)) if usable[i]]
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42
                                       ).fit(np.stack([usable[i][0] for i in fit]), y[fit])
        fm = {"model": model, "threshold": thr["standard"]}
        meva_alerts = sum(fall_alerts(json.loads(f.read_text()), fm) for f in sorted((MEVA_OUT / name).glob("*.json")))
        models[name] = {"model": model, "threshold": thr["standard"], "thresholds": thr, "pose_model": WEIGHTS,
                        "tracker": params}
        report["settings"][name] = {
            "auc": float(roc_auc_score(y, oof)), "recall_at_5pct_fpr": recall_at_fpr(oof, y),
            "recall_at_10pct_fpr": recall_at_fpr(oof, y, 0.10), "thresholds": thr, "meva_fall_alerts": meva_alerts,
            "gate_B": bool(meva_alerts <= base_meva + MEVA_SLACK),
            "gate_C": bool(recall_at_fpr(oof, y, 0.10) >= BASELINE_RECALL_10)}
    s = report["settings"]
    s["live"]["offer_optional_mode"] = bool(s["live"]["gate_B"] and s["live"]["gate_C"])
    t = s["age90_iou_cos"]
    t["offer_tracker_setting"] = bool(
        s["live"]["offer_optional_mode"] and t["gate_B"] and t["gate_C"]
        and t["recall_at_5pct_fpr"] >= s["live"]["recall_at_5pct_fpr"] + TRACKER_EXTRA_RECALL
        and t["auc"] >= s["live"]["auc"])
    out = Path(f"outputs/experiments/{time.strftime('%Y-%m-%d')}_e10_fall_v8m")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    if s["live"]["offer_optional_mode"]:
        chosen = "age90_iou_cos" if t["offer_tracker_setting"] else "live"
        joblib.dump(models[chosen], "cache/fall/fall_classifier_v8m.joblib")
        report["saved_classifier"] = {"file": "cache/fall/fall_classifier_v8m.joblib", "tracker": chosen}
        (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cache", "meva", "finish"])
    c = ap.parse_args().cmd
    if c == "cache":
        e8_tracker.build_cache(WEIGHTS, CACHE)
    else:
        {"meva": meva, "finish": finish}[c]()


if __name__ == "__main__":
    main()

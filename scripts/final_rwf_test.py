"""FINAL RWF-2000 test of the frozen system: the deployed pipeline, the paper-1 variants and VideoMAE.

Daya runs this once, after a --smoke run has passed:
    python scripts/kaggle_job.py --user dayanandaj --name final-rwf-test \
        --datasets vulamnguyen/rwf2000 dayanandaj/uniguard-person-weights \
        --kernels dayanandaj/uniguard-cata-rwf dayanandaj/uniguard-finetune-vmae \
        -- scripts/final_rwf_test.py --confirm_frozen
--smoke uses 4 TRAINING clips and never opens the test folder. Models and thresholds are fixed beforehand:
thresholds come from configs/cata_thresholds.json, the fall model file and the person-model file.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

VIDEOMAE_THRESHOLD = 0.306  # max-F1 on validation, fine-tuned VideoMAE (finetune val_scores.csv)
VARIANT_THRESHOLD = 0.5     # the threshold the paper-1 variants were compared at on validation
VARIANTS = ("baseline", "finetuned", "cata")
MODULES = {"violence_alert": "Violence", "distress_alert": "Distress", "suspicious_alert": "Suspicious activity"}


def counts(y: np.ndarray, hit: np.ndarray) -> dict[str, Any]:
    """Thresholded metrics for a yes/no decision."""
    tp, fp = int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum())
    fn, tn = int((~hit & (y == 1)).sum()), int((~hit & (y == 0)).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "false_alarm_rate": fp / max(fp + tn, 1), "f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "confusion_matrix": [[tn, fp], [fn, tp]]}


def summarise(df: pd.DataFrame, deployed_threshold: float) -> dict[str, Any]:
    """Metrics per scorer (with AUC) and per kind of pipeline alert (yes/no only)."""
    from sklearn.metrics import roc_auc_score

    y = df.label.to_numpy()
    scorers = [(v, v, VARIANT_THRESHOLD) for v in VARIANTS]
    scorers += [("cata_deployed_threshold", "cata", deployed_threshold),
                ("videomae_finetuned", "videomae_finetuned", VIDEOMAE_THRESHOLD)]
    out: dict[str, Any] = {"scorers": {}, "pipeline": {}}
    for name, column, t in scorers:
        s = df[column].to_numpy()
        out["scorers"][name] = {"auc": float(roc_auc_score(y, s)), "threshold": t, **counts(y, s >= t)}
    for name in (*MODULES, "any_alert"):
        out["pipeline"][name] = counts(y, df[name].to_numpy().astype(bool))
    return out


def from_output(member: str) -> Path:
    """Extract `member` from whichever attached notebook output holds it."""
    for archive in sorted(Path("/kaggle/input").rglob("out.zip")):
        with zipfile.ZipFile(archive) as z:
            if member in z.namelist():
                return Path(z.extract(member, "/kaggle/temp/weights"))
    raise FileNotFoundError(f"{member} is in no attached notebook output")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--confirm_frozen", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "scikit-learn==1.9.1"], check=True)
    import torch
    import torchvision
    from ultralytics import YOLO

    from run_pipeline import alert_config, load_violence
    from src.app.pipeline import analyse
    from src.experts.suspicious import SuspiciousExpert
    from src.features.videomae import finetuned_scorer
    from src.features.windows import sample_indices, window_bounds
    from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector
    from src.models.cata import load_cata
    from src.person.fall_classifier import load_fall_model
    from train_cata import CONFIGS, Model, load_small, predict

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = sorted({p.parent.parent for p in Path("/kaggle/input").rglob("train/Fight")})
    assert len(roots) == 1, roots
    torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
    YOLO("yolov8n-pose.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = yolo_pose_detector("yolov8n-pose.pt", device)

    cata_weights = from_output("cata.pt")
    variants = {}
    for name in VARIANTS:
        finetune, variant = CONFIGS[name]
        model = Model(finetune, variant, pretrained=False)
        model.load_state_dict(torch.load(from_output(f"{name}.pt"), map_location="cpu", weights_only=True))
        variants[name] = model.to(device).eval()
    load_cata(cata_weights)  # fail early if it does not load
    videomae = finetuned_scorer(device, from_output("videomae_finetuned.pt"))
    person_hits = sorted(Path("/kaggle/input").rglob("person_crime.pt"))
    assert len(person_hits) == 1, f"person-model dataset not attached: {person_hits}"
    person = torch.load(person_hits[0], map_location="cpu", weights_only=True)
    cfg, fall_model = alert_config(), load_fall_model()
    assert fall_model is not None
    frozen = {"violence_potential": cfg.t1_potential, "violence_critical": cfg.t2_critical,
              "fall": float(fall_model["threshold"]), "suspicious": float(person["threshold"])}
    print("thresholds", frozen, flush=True)

    if a.smoke:
        videos = [v for c in ("Fight", "NonFight") for v in sorted((roots[0] / "train" / c).glob("*.avi"))[:2]]
    else:
        videos = sorted(roots[0].glob("val/*/*.avi"))
    rows, failed, backbone = [], [], None
    for video in videos:
        try:
            tracked = track_video(video, detector, deepsort_tracker())
            expert = SuspiciousExpert(video, tracked, weights=str(person_hits[0]), backbone=backbone)
            backbone = expert.backbone
            result = analyse(tracked, load_violence(video, str(cata_weights)), alert_cfg=cfg,
                             fall_model=fall_model, suspicious=expert)
            clip = load_small(video)[None]
            frames = load_frames(video)
            picks = [[frames[s + int(j)] for j in sample_indices(e - s)]
                     for s, e in window_bounds(len(frames), tracked["fps"])]
            modules = [x["module"] for x in result["alerts"]]
            rows.append({"path": video.name, "label": int(video.parent.name == "Fight"),
                         **{n: float(predict(m, clip, device)[0]) for n, m in variants.items()},
                         "videomae_finetuned": max(videomae(p) for p in picks),
                         **{k: m in modules for k, m in MODULES.items()}, "any_alert": bool(modules)})
        except Exception as exc:  # one unreadable clip must not lose the whole run
            failed.append({"path": video.name, "error": repr(exc)})
            print("failed", video.name, repr(exc), flush=True)
        if len(rows) % 25 == 0:
            pd.DataFrame(rows).to_csv(out / "system_rwf_test.csv", index=False)
            print(len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "system_rwf_test.csv", index=False)
    if a.smoke:
        print(df.to_string())
        assert not failed, failed
        return
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    result = {"data_source": "RWF-2000 official val as test", "n": len(df), "failed": failed, "commit": commit,
              "frozen_thresholds": frozen, **summarise(df, cfg.t1_potential)}
    (out / "system_rwf_test.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def load_frames(video: Path) -> list[np.ndarray]:
    """Every frame as RGB (RWF clips are 5 s, so this fits in memory)."""
    import cv2

    cap, frames = cv2.VideoCapture(str(video)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


if __name__ == "__main__":
    main()

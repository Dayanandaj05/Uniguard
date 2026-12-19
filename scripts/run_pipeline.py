"""One command: video -> alerts.json and annotated.mp4. Telegram is never contacted.

Example: python scripts/run_pipeline.py my.mp4 --out outputs/demos/my
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.actions.evidence import save_evidence
from scripts.preprocess_rwf import motion_energy
from src.app.pipeline import analyse
from src.experts.suspicious import SuspiciousExpert
from src.features.runtime import read_windows
from src.features.windows import sample_indices, window_bounds
from src.fusion.alerts import load_alerts_config
from src.models.cata import load_cata, score
from src.xai.gradcam import gradcam
from src.person.fall_classifier import load_fall_model
from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector
from src.xai.render import render


def load_violence(video: Path, weights: str = "weights/cata_rwf.pt", device: str = "cpu"):
    """The paper-1 CATA scorer for this video, with its heatmap; None (reason printed) if unavailable."""
    try:
        model = load_cata(weights, device)
    except FileNotFoundError as exc:
        print(f"violence scorer unavailable: {exc}", file=sys.stderr)
        return None

    def read(start: int, end: int):
        rgb = read_windows(video, [(start, end)])[0]
        return rgb, motion_energy(rgb)

    def violence(i: int):
        return score(model, *read(*bounds[i]))

    def heat(start: int, end: int):
        return start + sample_indices(end - start), gradcam(model.backbone, [(model.head, 0.0, 1.0)], *read(start, end))

    cap = cv2.VideoCapture(str(video))
    bounds = window_bounds(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    violence.heat, violence.name, violence.bounds = heat, "CATA CNN-LSTM", bounds
    violence.frames = lambda i: read(*bounds[i])[0]
    return violence


def confirmed(violence, device: str = "cpu", t1: float | None = None):
    """CATA's scorer with VideoMAE confirming flagged windows, when configs/violence_confirm.json switches it on."""
    from src.experts.violence_confirm import load_config, with_confirmation
    from src.features.videomae import finetuned_scorer

    cfg = load_config()
    if violence is None or cfg is None:
        return violence
    t1 = alert_config().t1_potential if t1 is None else t1
    return with_confirmation(violence, finetuned_scorer(device), t1, cfg["t_confirm"], cfg.get("downgrade", 0.5))


def high_accuracy(violence, device: str, preset: str | None):
    """(scorer, alert-config overrides) for --high-accuracy: CATA + VideoMAE ensemble with its own thresholds.

    Thresholds: configs/violence_ensemble_site.json (from scripts/calibrate_site.py) if present, else the defaults in
    configs/violence_ensemble.json, with a warning, because thresholds from another domain do not transfer.
    """
    from src.experts.violence_ensemble import CONFIG, with_ensemble
    from src.features.videomae import finetuned_scorer

    site = Path("configs/violence_ensemble_site.json")
    base = json.loads(CONFIG.read_text())
    if site.is_file():
        t = json.loads(site.read_text())
    else:
        print("warning: high-accuracy mode with default thresholds (not calibrated on this camera); "
              "run scripts/calibrate_site.py on normal footage for reliable false-alarm rates.", file=sys.stderr)
        t = {"t1_potential": base[preset or "standard"]["t1_potential"], "t2_critical": base["t2_critical"]}
    if violence is None:
        return violence, None
    return with_ensemble(violence, finetuned_scorer(device)), t


def apply_preset(name: str | None, cfg, fall_model, suspicious):
    """Alert thresholds of a preset in configs/alert_presets.json (strict = 5% false-alarm budget, standard = 10%)."""
    if name is None:
        return cfg, fall_model
    preset = json.loads(Path("configs/alert_presets.json").read_text())[name]
    t1 = preset["violence_potential"]
    if suspicious is not None:
        suspicious.threshold = preset["suspicious"]
    return (replace(cfg, t1_potential=t1, release_threshold=t1 * 2 / 3),
            None if fall_model is None else dict(fall_model, threshold=preset["fall"]))


def alert_config(path: str = "configs/cata_thresholds.json"):
    """Alert thresholds chosen for the CATA model on validation, when they have been computed."""
    cfg = load_alerts_config()
    if not Path(path).is_file():
        return cfg
    t = json.loads(Path(path).read_text())
    return replace(cfg, t1_potential=t["t1_potential"], t2_critical=t["t2_critical"],
                   release_threshold=t["t1_potential"] * 2 / 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="weights/yolov8n-pose.pt")
    ap.add_argument("--high-accuracy", action="store_true", dest="high",
                    help="violence score = CATA + fine-tuned VideoMAE ensemble (slower, much more accurate; see README)")
    ap.add_argument("--preset", choices=["strict", "standard"], help="alert thresholds; default is what the config files hold")
    a = ap.parse_args()
    import torch

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    video, out = Path(a.video), Path(a.out)
    try:
        tracked = track_video(video, yolo_pose_detector(a.weights, device), deepsort_tracker())
    except ValueError as exc:  # unreadable, empty or non-video file: say so plainly, no traceback
        sys.exit(f"error: cannot read this video ({exc}). Use an MP4 or AVI that plays in a normal player.")
    t1 = json.loads(Path("configs/alert_presets.json").read_text())[a.preset]["violence_potential"] if a.preset else None
    violence, high_t = load_violence(video, device=device), None
    if a.high:
        violence, high_t = high_accuracy(violence, device, a.preset)
    else:
        violence = confirmed(violence, device, t1)
    try:
        suspicious = SuspiciousExpert(video, tracked, device=device)
    except FileNotFoundError as exc:
        print(f"suspicious-activity module off: {exc}", file=sys.stderr)
        suspicious = None
    cfg, fall_model = apply_preset(a.preset, alert_config(), load_fall_model(), suspicious)
    if high_t is not None:
        cfg = replace(cfg, t1_potential=high_t["t1_potential"], t2_critical=high_t["t2_critical"],
                      release_threshold=high_t["t1_potential"] * 2 / 3)
    result = analyse(tracked, violence, alert_cfg=cfg, fall_model=fall_model, suspicious=suspicious)
    out.mkdir(parents=True, exist_ok=True)
    render(video, tracked, result, out / "annotated.mp4")
    save_evidence(video, tracked, result, out / "evidence", getattr(violence, "heat", None))
    (out / "alerts.json").write_text(json.dumps({"data_source": str(video), **result}, indent=2))
    print(f"{len(result['windows'])} windows, {len(result['alerts'])} alerts -> {out}")


if __name__ == "__main__":
    main()

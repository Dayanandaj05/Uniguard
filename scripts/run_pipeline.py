"""One command: video -> alerts.json and annotated.mp4. Telegram is never contacted.

Example: python scripts/run_pipeline.py my.mp4 --out outputs/demos/my
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.actions.evidence import save_evidence
from scripts.preprocess_rwf import motion_energy
from src.app.pipeline import analyse
from src.common.paths import redact_paths
from src.common.video import frame_count
from src.experts.suspicious import SuspiciousExpert
from src.features.runtime import read_windows
from src.features.windows import sample_indices, window_bounds
from src.fusion.alerts import load_alerts_config
from src.fusion.arbitration import load_config as load_arbitration
from src.models.cata import load_cata, score
from src.xai.gradcam import gradcam
from src.person.fall_classifier import load_fall_model
from src.app.signs import LIVE_HOLDS, add_signs
from src.frontend.tracks import deepsort_tracker, track_video, yolo_pose_detector
from src.xai.render import render


def load_violence(video: Path, weights: str = "weights/cata_rwf.pt", device: str = "cpu"):
    """The paper-1 CATA scorer for this video, with its heatmap; None (reason printed) if unavailable."""
    try:
        model = load_cata(weights, device)
    except FileNotFoundError as exc:
        print(redact_paths(f"violence scorer unavailable: {exc}"), file=sys.stderr)
        return None

    def read(start: int, end: int):
        rgb = read_windows(video, [(start, end)])[0]
        return rgb, motion_energy(rgb)

    def violence(i: int):
        return score(model, *read(*bounds[i]))

    def heat(start: int, end: int):
        return start + sample_indices(end - start), gradcam(model.backbone, [(model.head, 0.0, 1.0)], *read(start, end))

    cap = cv2.VideoCapture(str(video))
    bounds = window_bounds(frame_count(video), cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    violence.heat, violence.name, violence.bounds = heat, "CATA CNN-LSTM", bounds
    violence.frames = lambda i: read(*bounds[i])[0]
    return violence


def demo_violence(video: Path, demo: dict, device: str, log: dict):
    """The violence scorer a pinned config names. A VideoMAE config falls back to its CATA block if weights are missing."""
    if demo.get("violence_model") == "videomae":
        from src.experts.violence_videomae import videomae_violence

        try:  # CPU: one window takes under the 2.5 s stride, and its gradient heatmap is far slower on MPS
            return videomae_violence(video, demo["weights"]["violence"], "cpu")
        except FileNotFoundError as exc:
            back = demo["fallback"]
            log["notes"].append(f"VideoMAE violence model unavailable ({exc}); CATA and its own thresholds used instead.")
            demo["thresholds"].update(violence_potential=back["violence_potential"],
                                      violence_critical=back["violence_critical"])
            return load_violence(video, back["weights"], device)
    return load_violence(video, demo["weights"]["violence"], device)


def demo_fall_video(video: Path, demo: dict, tracked: dict, device: str):
    """(score, threshold) per window from the video fall model a pinned config names; None if it names none."""
    weights = demo["weights"]
    if "fall_video_full" not in weights:
        return None
    from src.experts.fall_videomae import VideoFall
    from src.features.runtime import read_frames

    model = VideoFall(weights["fall_video_full"], weights["fall_video_crop"], device)

    def score_window(start: int, end: int) -> tuple[float, float]:
        picks = [start + int(i) for i in sample_indices(end - start)]
        got = read_frames(video, picks)
        frames = [got[i] for i in picks if i in got]
        boxes = [b for track in tracked["boxes"] for b in track[start:end] if b is not None]
        return (model(frames, np.array(boxes)) if frames else 0.0), demo["thresholds"]["fall_video"]

    return score_window


VIT_CONFIG = Path("configs/vit_cata.json")


def vit_violence(video: Path, device: str, preset: str | None):
    """(scorer, thresholds) for --violence-model vit: a fine-tuned ViT backbone under our CATA head (E14/E15), seeds averaged.

    configs/vit_cata.json (written by scripts/make_vit_config.py only for a model that passed E15) names the weights and the
    thresholds. No Grad-CAM (a ViT has no convolutional map); the frame attention is kept.
    """
    from src.models.vit_cata import VitCataScorer

    if not VIT_CONFIG.is_file():
        sys.exit("error: --violence-model vit needs configs/vit_cata.json (scripts/make_vit_config.py, after E15).")
    cfg = json.loads(VIT_CONFIG.read_text())
    try:
        model = VitCataScorer(cfg["weights"], device)
    except FileNotFoundError as exc:
        sys.exit(redact_paths(f"error: fine-tuned ViT weights missing: {exc}"))
    cap = cv2.VideoCapture(str(video))
    bounds = window_bounds(frame_count(video), cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    def read(start: int, end: int):
        rgb = read_windows(video, [(start, end)])[0]
        return rgb, motion_energy(rgb)

    def violence(i: int):
        return model(*read(*bounds[i]))

    violence.name, violence.bounds = cfg["name"], bounds
    violence.frames = lambda i: read(*bounds[i])[0]
    return violence, cfg[preset or "standard"]


def clip_ensemble(violence, device: str, preset: str | None):
    """(scorer, thresholds) for --violence-model ensemble: CATA + frozen CLIP-CATA, mean of logits (experiment E11).

    Thresholds are configs/clip_ensemble_thresholds.json, which E11 writes only when its rule passed. CATA still supplies
    the attention and heatmap; CLIP-CATA runs on every window, so this mode is slower.
    """
    from src.experts.violence_ensemble import with_ensemble
    from src.models.clip_cata import ClipCata

    path = Path("configs/clip_ensemble_thresholds.json")
    if not path.is_file():
        sys.exit("error: --violence-model ensemble needs configs/clip_ensemble_thresholds.json (written by E11 when it passes).")
    if violence is None:
        return None, None
    model = ClipCata("weights/cata_clip.pt", device)
    scorer = lambda frames: model(np.stack(frames), motion_energy(np.stack(frames)))[0]
    return with_ensemble(violence, scorer, partner="CLIP-CATA"), json.loads(path.read_text())[preset or "standard"]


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
    ap.add_argument("--accurate-falls", action="store_true", dest="accurate_falls",
                    help="yolov8m-pose detector + its own fall classifier and thresholds (E10); about 2x slower tracking")
    ap.add_argument("--high-accuracy", action="store_true", dest="high",
                    help="violence score = CATA + fine-tuned VideoMAE ensemble (slower, much more accurate; see README)")
    ap.add_argument("--suspicious", action="store_true", help="with --config: also run the experimental suspicious-activity module")
    ap.add_argument("--preset", choices=["strict", "standard"], help="alert thresholds; default is what the config files hold")
    ap.add_argument("--violence-model", choices=["cata", "ensemble", "vit"], default="cata", dest="vmodel",
                    help="cata = paper-1 reproduction (default); ensemble = CATA + frozen CLIP features under our CATA head (E11); vit = fine-tuned ViT + our CATA head (E15)")
    ap.add_argument("--config", help="pinned demo file (configs/demo.yaml): weights and thresholds; overrides --preset")
    a = ap.parse_args()
    a.demo = None
    if a.config:
        import yaml

        a.demo = yaml.safe_load(Path(a.config).read_text())
        if a.accurate_falls or a.high or a.vmodel != "cata":
            ap.error("--config pins the models; drop the other model options")
        a.weights = a.demo["weights"]["pose"]
    if a.accurate_falls:
        if a.weights != "weights/yolov8n-pose.pt":
            ap.error("--accurate-falls sets the pose weights itself; drop --weights")
        a.weights = "weights/yolov8m-pose.pt"
    if a.vmodel != "cata" and a.high:
        ap.error("--violence-model ensemble/vit and --high-accuracy are alternatives; pick one")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {"video": str(a.video), "preset": a.preset or "config files", "high_accuracy": a.high,
                 "started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "error", "stages_s": {}, "modules": {},
                 "notes": ["Track IDs can change when a person's posture changes (for example after a fall); an alert names "
                           "the ID the person had when it fired."]}
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _run(a, out, log)
        log["status"] = "ok"
    except FileNotFoundError as exc:  # a missing model or config: name it, without a traceback full of local paths
        log["error"] = str(exc)
        sys.exit(redact_paths(f"error: a required file is missing ({exc})"))
    finally:  # the log is written even when the run fails, so the dashboard can say why
        log["warnings"] = sorted({f"{w.category.__name__}: {str(w.message).strip()[:200]}" for w in caught}) \
            if "caught" in locals() else []
        log["total_s"] = round(time.perf_counter() - t0, 1)
        (out / "run_log.json").write_text(redact_paths(json.dumps(log, indent=2)))


def _run(a: argparse.Namespace, out: Path, log: dict) -> None:
    import torch

    def stage(name: str, since: float) -> float:
        print(f"STAGE done {name}", flush=True)
        now = time.perf_counter()
        log["stages_s"][name] = round(now - since, 1)
        return now

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    log["device"] = device
    video = Path(a.video)
    t = time.perf_counter()
    try:
        tracked = track_video(video, yolo_pose_detector(a.weights, device), deepsort_tracker())
    except ValueError as exc:  # unreadable, empty or non-video file: say so plainly, no traceback
        log["error"] = str(exc)
        sys.exit(redact_paths(f"error: cannot read this video ({exc}). Use an MP4 or AVI that plays in a normal player."))
    t = stage("tracking", t)
    log.update(fps=tracked["fps"], frames=tracked["num_frames"], people_tracks=len(tracked["track_ids"]))
    t1 = json.loads(Path("configs/alert_presets.json").read_text())[a.preset]["violence_potential"] if a.preset else None
    high_t = None
    if a.demo is None:
        violence = load_violence(video, device=device)
    else:
        violence = demo_violence(video, a.demo, device, log)
    log["modules"]["violence"] = f"on ({violence.name})" if violence is not None else "off (weights missing)"
    if a.vmodel == "vit":
        vit, high_t = vit_violence(video, device, a.preset)
        violence = vit
        log["modules"]["violence"] = f"on ({vit.name})"
        log["notes"].append("Violence scored by a fine-tuned ViT backbone under our CATA head (experimental, a deviation from "
                            "paper 1; no spatial heatmap); thresholds from RWF and RLVS validation normals, not this camera.")
    elif a.vmodel == "ensemble":
        violence, high_t = clip_ensemble(violence, device, a.preset)
        log["modules"]["violence"] += " + CLIP-CATA ensemble"
        log["notes"].append("Violence scored by CATA + frozen CLIP ViT-B/16 under our CATA head (experimental, a deviation "
                            "from paper 1); thresholds from RWF-validation normals, not calibrated on this camera.")
    elif a.high:
        violence, high_t = high_accuracy(violence, device, a.preset)
        log["modules"]["violence"] += " + VideoMAE ensemble"
        if not Path("configs/violence_ensemble_site.json").is_file():
            log["notes"].append("High-accuracy mode used default thresholds, not calibrated on this camera: false alarms may "
                                "be higher than the setting says (scripts/calibrate_site.py).")
    else:
        violence = confirmed(violence, device, t1)
    try:
        if a.demo and a.demo.get("suspicious_default") == "off" and not a.suspicious:
            raise FileNotFoundError("experimental, off by default; add --suspicious")
        if a.demo and a.demo.get("suspicious_model") == "scene":
            from src.experts.scene_live import FileScene

            suspicious = FileScene(video, a.demo["weights"]["suspicious"], device)
            suspicious.threshold = a.demo["thresholds"]["suspicious"]
        else:
            suspicious = SuspiciousExpert(video, tracked, device=device) if a.demo is None else \
                SuspiciousExpert(video, tracked, a.demo["weights"]["suspicious"], device=device)
        log["modules"]["suspicious"] = "on"
    except FileNotFoundError as exc:
        print(redact_paths(f"suspicious-activity module off: {exc}"), file=sys.stderr)
        suspicious = None
        log["modules"]["suspicious"] = f"off ({exc})"
    fall_model = load_fall_model(a.demo["weights"]["fall"] if a.demo else
                                 "cache/fall/fall_classifier_v8m.joblib" if a.accurate_falls else
                                 "cache/fall/fall_classifier.joblib")
    if a.accurate_falls and fall_model is None:
        sys.exit("error: --accurate-falls needs cache/fall/fall_classifier_v8m.joblib (written by scripts/e10_fall_v8m.py finish).")
    log["modules"]["fall"] = "classifier" if fall_model is not None else "rules only (classifier missing)"
    cfg, fall_model = apply_preset(a.preset, alert_config(), fall_model, suspicious)
    if a.accurate_falls:  # its own thresholds (10% / 5% of normal clips, leave-one-subject-out), not the yolov8n ones
        fall_model = dict(fall_model, threshold=fall_model["thresholds"][a.preset or "standard"])
        log["modules"]["fall"] = "classifier (yolov8m-pose, accurate mode)"
        log["notes"].append("Fall module uses yolov8m-pose and its own classifier (E10); other modules were tuned on yolov8n boxes.")
    if a.demo:
        th = a.demo["thresholds"]
        cfg = replace(cfg, t1_potential=th["violence_potential"], t2_critical=th["violence_critical"],
                      release_threshold=th["violence_potential"] * 2 / 3)
        fall_model = None if fall_model is None else dict(fall_model, threshold=th["fall"])
        if suspicious is not None:
            suspicious.threshold = th["suspicious"]
        log["preset"] = a.demo["name"]
    fall_video = None if a.demo is None else demo_fall_video(video, a.demo, tracked, device)
    if fall_video is not None:
        log["modules"]["fall"] = "video model; the body-point classifier names the person"
    if high_t is not None:
        cfg = replace(cfg, t1_potential=high_t["t1_potential"], t2_critical=high_t["t2_critical"],
                      release_threshold=high_t["t1_potential"] * 2 / 3)
    log["thresholds"] = {"violence_potential": cfg.t1_potential, "violence_critical": cfg.t2_critical,
                         "fall": a.demo["thresholds"]["fall_video"] if fall_video is not None else
                         None if fall_model is None else fall_model["threshold"],
                         "suspicious": None if suspicious is None else suspicious.threshold}
    t = stage("models_loaded", t)
    arbitration = load_arbitration()
    log["modules"]["arbitration"] = "off" if arbitration is None else str(arbitration)
    result = analyse(tracked, violence, alert_cfg=cfg, fall_model=fall_model, suspicious=suspicious,
                     arbitration=arbitration, fall_video=fall_video,
                     **({"holds": LIVE_HOLDS} if a.demo else {}))
    if a.demo:  # the live app's distress signs, on a recording
        result["alerts"] = add_signs(result["alerts"], video, tracked)
        log["modules"]["distress signs"] = "on"
    t = stage("scoring", t)
    render(video, tracked, result, out / "annotated.mp4")
    t = stage("annotated_video", t)
    save_evidence(video, tracked, result, out / "evidence", getattr(violence, "heat", None))
    stage("evidence", t)
    (out / "alerts.json").write_text(json.dumps({"data_source": str(video), **result}, indent=2))
    log["windows"], log["alerts"] = len(result["windows"]), len(result["alerts"])
    print(f"{len(result['windows'])} windows, {len(result['alerts'])} alerts -> {out}")


if __name__ == "__main__":
    main()

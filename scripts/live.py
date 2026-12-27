"""Watch one camera (or a file replayed as a camera) and serve the operator screens.

    scripts/live.sh --source webcam:0 | rtsp://USER:PASSWORD@HOST/STREAM | file:PATH [--loop]
    scripts/live.sh                      review recordings only, no camera
    scripts/live.sh --fall-model keypoints ...    the earlier fall model

Then open http://127.0.0.1:8700. --no-ui prints status lines instead. Telegram is a dry run unless
configs/live.yaml says otherwise. Incidents and evidence are written under outputs/live/.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.paths import redact_paths
from src.live.config import load_live_config
from src.live.engine import Engine
from src.live.models import LiveModels
from src.live.sources import make_source
from src.live.store import IncidentStore


# the same violence model and thresholds; only the fall model differs
FALL_MODELS = {"video": "configs/demo_final.yaml", "keypoints": "configs/demo_mission.yaml"}


def settings(a: argparse.Namespace) -> dict:
    cfg = load_live_config(a.config)
    if a.fall_model:
        cfg["models"] = FALL_MODELS[a.fall_model]
    if a.models:
        cfg["models"] = a.models
    if a.out:
        cfg["storage"]["folder"] = a.out
    if (a.source or "").startswith("demo:"):  # settings changed during a demo must not touch the real camera's
        cfg["camera"].update(name="Demo camera", rules=str(Path(cfg["storage"]["folder"]) / "demo_camera.json"))
    return cfg


def build(a: argparse.Namespace, cfg: dict) -> Engine:
    source = make_source(a.source, loop=a.loop or cfg["camera"]["loop_files"], speed=a.speed,
                         read_timeout_s=cfg["health"]["read_timeout_s"])
    print(f"loading the models of {cfg['models']} ...", flush=True)
    models = LiveModels(cfg["models"])
    tracker = models.new_tracker()
    models.warm_up(tracker)
    return Engine(source, cfg, models, IncidentStore(cfg["storage"]["folder"]), tracker)


def serve(a: argparse.Namespace, cfg: dict) -> None:
    """The operator screens, with a camera if a source was given."""
    import uvicorn
    import yaml

    from src.web.jobs import ReviewJobs
    from src.web.server import Operator, create_app

    engine = build(a, cfg) if a.source else None
    if engine is None:
        pinned = yaml.safe_load((ROOT / cfg["models"]).read_text())
        thresholds, name = dict(pinned["thresholds"]), str(pinned["name"])
        violence = "VideoMAE-Base (fine-tuned)" if pinned.get("violence_model") == "videomae" else "CATA CNN-LSTM"
        store = IncidentStore(cfg["storage"]["folder"])
    else:
        models, store = engine.models, engine.store
        thresholds, name, violence = models.thresholds, models.version, models.violence_name
    jobs = ReviewJobs(Path(cfg["storage"]["folder"]) / "recordings", cfg["models"], cfg["storage"]["max_age_days"])
    jobs.clean()
    app = create_app(Operator(engine, store, jobs, cfg, thresholds, name, violence))
    if engine is not None:
        engine.start()
    print(f"UniGuard: open http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning", timeout_graceful_shutdown=3)
    finally:
        jobs.cancel_all()
        if engine is not None:
            clean = engine.stop()
            print(f"stopped{'' if clean else ' (a worker did not end in time)'}")


def line(s: dict) -> str:
    d = s["decision"] or {}
    text = f"{s['timestamp'][11:]} {s['state']:<8} {s['level'] or '-':<9}"
    if d:
        text += (f" window {d['start']:.1f}-{d['end']:.1f}s violence {d['violence_score']:.2f} fall {d['fall_score']:.2f}"
                 f" suspicious {d['suspicious_score']:.2f} delay {d['delay_s']:.1f}s")
        if d["level"] != "Normal":
            text += f" | {d['module']}: {d['why']}"
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help='"webcam:N", "rtsp://..." or "file:PATH"; leave out to review recordings only')
    ap.add_argument("--port", type=int, default=8700)
    ap.add_argument("--no-ui", action="store_true", help="print status lines instead of serving the screens")
    ap.add_argument("--loop", action="store_true", help="replay a file again and again")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed of a file (1 = real time)")
    ap.add_argument("--config", help="live settings (default configs/live.yaml)")
    pick = ap.add_mutually_exclusive_group()
    pick.add_argument("--fall-model", choices=sorted(FALL_MODELS), help="video (default since 27 Dec) or keypoints, the earlier one")
    pick.add_argument("--models", help="pinned model file, e.g. configs/demo.yaml for the CATA violence model")
    ap.add_argument("--out", help="folder for incidents and evidence (default outputs/live)")
    ap.add_argument("--seconds", type=float, help="stop after this long")
    ap.add_argument("--summary", help="write the decisions, incidents and timings to this JSON file")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    try:
        cfg = settings(a)
        if not (a.no_ui or a.summary or a.seconds):
            serve(a, cfg)
            return
        if not a.source:
            sys.exit("error: --no-ui needs a --source")
        engine = build(a, cfg)
    except (FileNotFoundError, ValueError) as exc:
        missing = getattr(exc, "filename", None)
        sys.exit(redact_paths(f"error: no such file: {missing}" if missing else f"error: {exc}"))
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    engine.start()
    seen, printed, waited = 0, None, 0.0
    while not stop.wait(0.25):
        waited += 0.25
        s = engine.status()
        now = (s["state"], engine.counts["windows"])
        if now != printed:
            print(line(s), flush=True)
            printed = now
        for row in reversed(engine.store.recent(20)):
            if row["id"] > seen:
                seen = row["id"]
                if waited > 0.25:
                    print(f"  INCIDENT {row['id']}: {row['level']} {row['module']}: {row['reason']}", flush=True)
        if engine.finished() or (a.seconds and waited >= a.seconds):
            break
    if engine.input_ended:
        engine.wait_finished(60)
    status = engine.status()
    clean = engine.stop()
    print(f"stopped{'' if clean else ' (a worker did not end in time)'}: {status['counts']}, dropped {status['dropped']}")
    if a.summary:
        out = {"data_source": redact_paths(a.source.split('@')[-1]), "status": status,
               "decisions": list(engine.decisions), "incidents": engine.store.recent(100),
               "timings": {k: list(v) for k, v in engine.timings.items()}}
        Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

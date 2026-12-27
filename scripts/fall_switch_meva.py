"""False alerts of the video fall model on 10.81 h of normal MEVA footage, after it was made the default (EXPERIMENTS.md S10-F).

    python scripts/fall_switch_meva.py screen   # every 5 s window, both views, offline
    python scripts/fall_switch_meva.py play     # the real live app, at real speed, on every video that could give an alert
    python scripts/fall_switch_meva.py report --out outputs/mission/meva_video_fall.json

`play` takes: videos with a window scoring 0.5 or more in `screen`, videos in which the earlier run (old fall model) raised
an alert, and four others drawn with seed 42 as a check. A video outside these had no alert of any kind before, and has no
window near the new threshold (0.84), so it counts as zero alerts. That is sure for falls. The replay gave a posture alert
where the earlier run had none, so for the other kinds the count is a lower bound (`limit` in the report). The footage was used once before, with the old model.
"""
from __future__ import annotations

import argparse
import json
import queue
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
WORK, VIDEOS, BEFORE = ROOT / "cache/mission/meva_video_fall", ROOT / "cache/locked/meva_normal", ROOT / "outputs/mission/locked_meva_live.json"
CONFIG, NEAR, BATCH = "configs/demo_final.yaml", 0.5, 8


def windows_of(path: Path):
    """For each 5 s window: its bounds and its 16 frames, as the live app samples them. One pass over the file."""
    import cv2

    from src.common.video import frame_count
    from src.features.windows import sample_indices, window_bounds

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    bounds = window_bounds(frame_count(path), fps)
    picks = [[s + int(i) for i in sample_indices(e - s)] for s, e in bounds]
    wanted, kept, k, n = {i for p in picks for i in p}, {}, 0, 0
    while cap.grab():
        if n in wanted:
            kept[n] = cap.retrieve()[1]
        n += 1
        while k < len(picks) and picks[k][-1] < n:
            yield bounds[k], fps, [kept[i] for i in picks[k]]
            k += 1
            for old in [i for i in kept if k >= len(picks) or i < picks[k][0]]:
                del kept[old]
    cap.release()


def score(model, people, pool, batch: list, device: str) -> list[list]:
    """[start, fall score, boxes seen] per window: VideoFall's own steps, several windows at a time."""
    import torch

    from src.experts.fall_videomae import people_box, prepare

    views = [[], []]
    counts = []
    for _, clip in batch:
        found = people.predict(clip[::2], device=device, verbose=False, conf=0.4, classes=[0])
        boxes = np.concatenate([r.boxes.xyxy.cpu().numpy() for r in found]).reshape(-1, 4).astype(np.float64)
        box = people_box(boxes, *clip[0].shape[:2])
        views[0].append(clip)
        views[1].append(clip if box is None else [f[box[1]:box[3], box[0]:box[2]] for f in clip])
        counts.append(len(boxes))
    logits = []
    for net, clips in zip(model.models, views):
        x = torch.from_numpy(np.stack(list(pool.map(prepare, clips)))).to(device)
        with torch.no_grad():
            out = net(pixel_values=x).logits.float().cpu().numpy()
        logits.append(out[:, 1] - out[:, 0])
    p = 1.0 / (1.0 + np.exp(-np.mean(logits, axis=0)))
    return [[start, round(float(v), 6), n] for (start, _), v, n in zip(batch, p, counts)]


def screen() -> None:
    import torch
    import yaml
    from ultralytics import YOLO

    from src.experts.fall_videomae import VideoFall, _shrink

    WORK.mkdir(parents=True, exist_ok=True)
    log = WORK / "windows.jsonl"
    done = {json.loads(x)["video"] for x in log.read_text().splitlines()} if log.is_file() else set()
    w = yaml.safe_load((ROOT / CONFIG).read_text())["weights"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, people = VideoFall(ROOT / w["fall_video_full"], ROOT / w["fall_video_crop"], device), YOLO(str(ROOT / w["pose"]))
    todo = [p for p in sorted(VIDEOS.glob("[!.]*.mp4")) if p.stem not in done]
    batches: queue.Queue = queue.Queue(maxsize=3)  # small, so a few seconds of frames are in memory, not a whole video

    def decode() -> None:
        try:
            for path in todo:
                batch = []
                for bounds, fps, frames in windows_of(path):
                    batch.append((round(bounds[0] / fps, 2), [_shrink(f, 960) for f in frames]))
                    if len(batch) == BATCH:
                        batches.put((path.stem, batch, False))
                        batch = []
                batches.put((path.stem, batch, True))
            batches.put(None)
        except BaseException as exc:  # shown by the main thread
            batches.put(exc)

    threading.Thread(target=decode, daemon=True).start()
    rows, count = [], 0
    with ThreadPoolExecutor(4) as pool:
        while (item := batches.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            name, batch, last = item
            if batch:
                rows += score(model, people, pool, batch, device)
            if last:
                with log.open("a") as fh:
                    fh.write(json.dumps({"video": name, "windows": rows}) + "\n")
                count += 1
                print(count, len(todo), name, max(r[1] for r in rows), flush=True)
                rows = []
    print("SCREENED", flush=True)


def chosen() -> dict[str, list[str]]:
    """Which videos to play, by reason."""
    rows = [json.loads(x) for x in (WORK / "windows.jsonl").read_text().splitlines()]
    near = sorted(r["video"] for r in rows if max(w[1] for w in r["windows"]) >= NEAR)
    before = sorted({i["video"] for i in json.loads(BEFORE.read_text())["incidents"] if i["level"] != "Watch"})
    rest = sorted({r["video"] for r in rows} - set(near) - set(before))
    return {"near": near, "before": before, "check": sorted(random.Random(42).sample(rest, min(4, len(rest))))}


def play() -> None:
    import mission_meva_live
    from src.live import config as live_config

    pick = chosen()
    (WORK / "chosen.json").write_text(json.dumps(pick, indent=1))
    folder = WORK / "videos"
    folder.mkdir(exist_ok=True)
    for name in sorted({v for group in pick.values() for v in group}):
        link = folder / f"{name}.mp4"
        if not link.is_symlink():
            link.symlink_to(VIDEOS / f"{name}.mp4")
    load = live_config.load_live_config
    live_config.load_live_config = lambda path: dict(load(path), models=CONFIG)
    mission_meva_live.run(folder, WORK / "play")


def report(out: Path) -> None:
    from scipy.stats import chi2

    from src.live.store import IncidentStore
    import mission_meva_live

    before, pick = json.loads(BEFORE.read_text()), json.loads((WORK / "chosen.json").read_text())
    rows = {json.loads(x)["video"]: json.loads(x)["windows"] for x in (WORK / "windows.jsonl").read_text().splitlines()}
    done = mission_meva_live.finished(WORK / "play")
    wanted = {v for group in pick.values() for v in group}
    if set(done) != wanted or len(rows) != before["videos"]:
        sys.exit(f"not finished: {len(done)} of {len(wanted)} played, {len(rows)} of {before['videos']} screened")
    stores = {p.name: IncidentStore(p / "store").recent(1000000) for p in (WORK / "play").glob("part*")}
    incidents = [{"video": name, "camera": name.split(".")[-2], "at_s": round(r["stream_start"] - v["start"], 1),
                  **{k: r[k] for k in ("module", "category", "level", "peak_score", "reason")}}
                 for name, v in sorted(done.items()) for r in stores[v["part"]]
                 if v["start"] - 1e-6 <= r["stream_end"] <= v["end"] + 6]
    hours = before["hours"]

    def rate(n: int) -> dict:
        low = chi2.ppf(0.025, 2 * n) / 2 if n else 0.0
        return {"alerts": n, "per_hour": round(n / hours, 2),
                "ci95": [round(low / hours, 2), round(chi2.ppf(0.975, 2 * n + 2) / 2 / hours, 2)]}

    alarms = [i for i in incidents if i["level"] != "Watch"]
    kinds = sorted({f"{i['module']}: {i['category']}" for i in alarms} | {"Distress: fall"})
    minutes = [json.loads(x) for p in (WORK / "play").glob("part*/minutes.jsonl") for x in p.read_text().splitlines()]
    peak = np.array([w[1] for v in rows.values() for w in v])
    result = {
        "data_source": "MEVA cameras G329, G638, G639 (CC BY 4.0; 720p); all windows scored offline, then the live app at real speed on every video that could alert",
        "note": "second use of this footage (first: the old fall model, 26 Dec); nothing was tuned on it. Everyday activity, not hand-checked: every alert counts as false",
        "limit": "falls: every window was scored. Other kinds: only the played videos can show an alert, so all_alerts is a lower bound",
        "highest_fall_score": round(float(peak.max()), 3),
        "models": CONFIG, "videos": len(rows), "hours": hours, "windows_screened": int(len(peak)),
        "windows_at_threshold_offline": int((peak >= 0.8404227002109349).sum()),
        "played_live": {k: len(v) for k, v in pick.items()}, "played_live_total": len(done),
        "alerts_in_check_videos": sum(i["video"] in pick["check"] for i in alarms),
        "all_alerts": rate(len(alarms)), "critical": rate(sum(i["level"] == "Critical" for i in alarms)),
        "by_category": {k: rate(sum(f"{i['module']}: {i['category']}" == k for i in alarms)) for k in kinds},
        "by_camera": {c: {"hours": v["hours"], "alerts": sum(i["camera"] == c for i in alarms)} for c, v in before["by_camera"].items()},
        "silent_watch_entries": len(incidents) - len(alarms),
        "windows_dropped": minutes[-1]["dropped"] if minutes else None,
        "slowest_decision_s": max((m["delay_max_s"] or 0 for m in minutes), default=None),
        "old_model": {k: before[k] for k in ("all_alerts", "by_category")}, "incidents": incidents}
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "incidents"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["screen", "play", "report"])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    report(a.out) if a.step == "report" else {"screen": screen, "play": play}[a.step]()

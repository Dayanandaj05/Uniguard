"""S2: the scene model on real 5 s windows, against the live per-person model (rule in docs/build/EXPERIMENTS.md).

    python scripts/night_scene_s2.py --features cache/kaggle_runs/night-scenewin/out --out .../s2.json

UCF videos are scored by the fold heads that did not train on them; MEVA normal videos (cache/normal/meva, never
in the UCF training) by all heads, with windows cut every 2.5 s as in live mode. No test video is read.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "scripts" / "overnight"):
    sys.path.insert(0, str(p))
from night_scene_live import BUDGETS, at_budget, person_scores  # noqa: E402
from night_scene_windows import windows  # noqa: E402
from ucf_mil import CKPT, MIL, load  # noqa: E402
from src.experts.scene_ucf import SEGMENTS, SceneModel, unit  # noqa: E402

BUDGET, MERGE_S = 0.025, 30.0


def heads() -> tuple[list[MIL], dict[str, list[int]]]:
    """The 15 fold heads, and for every training video the three that did not see it."""
    d = load()
    train = np.flatnonzero(d["split"] == "train")
    models = []
    for state in torch.load(CKPT / "both_topk.pt", map_location="cpu", weights_only=True):
        model = MIL(1280, "topk")
        model.load_state_dict(state)
        models.append(model.eval())
    unseen: dict[str, list[int]] = {}
    at = 0
    for seed in (0, 1, 2):
        for _, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, d["cls"][train]):
            for i in train[held]:
                unseen.setdefault(str(d["names"][i]), []).append(at)
            at += 1
    return models, unseen


@torch.no_grad()
def window_scores(vmae: np.ndarray, clip: np.ndarray, models: list[MIL]) -> np.ndarray:
    x = torch.from_numpy(np.concatenate([unit(vmae.astype(np.float32)), unit(clip.astype(np.float32))], -1))
    logit = np.mean([m.out(m.body(x))[:, 0].numpy() for m in models], axis=0)
    return 1 / (1 + np.exp(-logit))


def meva(scene: SceneModel, models: list[MIL], cache: Path) -> tuple[list[np.ndarray], list[np.ndarray], float, list[float]]:
    """(window scores, window end seconds) per MEVA video, hours, and seconds per window on this machine."""
    scored, ends, hours, cost = [], [], 0.0, []
    cache.mkdir(parents=True, exist_ok=True)
    for video in sorted((ROOT / "cache/normal/meva").glob("*.avi")):
        f = cache / f"{video.stem}.npz"
        if not f.is_file():
            frames, starts, h = windows(video, 2.5)
            v, c, per = [], [], []
            for i in range(0, len(frames), SEGMENTS):
                part = frames[i:i + SEGMENTS]
                k = len(part)
                part = np.concatenate([part, np.repeat(part[-1:], SEGMENTS - k, axis=0)])
                t = time.time()
                vf, cf = scene.features(part)
                if k == SEGMENTS:
                    per.append((time.time() - t) / SEGMENTS)
                v.append(vf[:k])
                c.append(cf[:k])
            np.savez_compressed(f, vmae=np.concatenate(v), clip=np.concatenate(c), starts=starts, hours=h,
                                seconds_per_window=np.array(per))
        d = np.load(f)
        scored.append(window_scores(d["vmae"], d["clip"], models))
        ends.append(d["starts"] + 5.0)
        hours += float(d["hours"])
        cost += d["seconds_per_window"].tolist()
    return scored, ends, hours, cost


def incidents(scores: np.ndarray, ends: np.ndarray, t: float) -> int:
    last, count = None, 0
    for end in ends[scores >= t]:
        count += last is None or end - last >= MERGE_S
        last = end
    return int(count)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    models, unseen = heads()
    person = person_scores(ROOT / "cache/person/ucf_person.npz", ROOT / "weights/person_crime.pt")
    names, y, best, share, hours, flagged = [], [], [], [], [], {}
    per_video = {}
    for f in sorted(Path(a.features).glob("*.npz")):
        d = np.load(f)
        name = str(d["name"])
        if name not in unseen or name not in person:
            continue
        s = window_scores(d["vmae"], d["clip"], [models[i] for i in unseen[name]])
        names.append(name)
        y.append(person[name][1])
        best.append(s.max())
        per_video[name] = s
        hours.append(float(d["hours"]))
    y, best = np.array(y), np.array(best)
    pers = np.array([person[n][0] for n in names])
    scene_at = {str(b): at_budget(best, y, b) for b in BUDGETS}
    person_at = {str(b): at_budget(pers, y, b) for b in BUDGETS}
    t = scene_at[str(BUDGET)]["threshold"]
    normal_windows = np.concatenate([per_video[n] for n, v in zip(names, y) if v == 0])
    scored, ends, meva_hours, cost = meva(SceneModel(), models, ROOT / "cache/night/meva_scene")
    alarms = sum(incidents(s, e, t) for s, e in zip(scored, ends))
    result = {
        "data_source": "UCF-Crime subset, training videos only (heads out-of-fold), real 5 s windows; MEVA normal footage",
        "videos": {"normal": int((y == 0).sum()), "suspicious": int((y == 1).sum())},
        "scene": scene_at, "person": person_at, "threshold": t,
        "normal_window_false_alarm_rate": float((normal_windows >= t).mean()),
        "meva": {"hours": meva_hours, "windows": int(sum(map(len, scored))), "incidents": alarms,
                 "highest_window_score": float(max(s.max() for s in scored))},
        "seconds_per_window_p95": float(np.percentile(cost, 95)) if cost else None,
    }
    result["checks"] = {
        "recall_10_points_above_person": scene_at[str(BUDGET)]["recall"] >= person_at[str(BUDGET)]["recall"] + 0.10,
        "meva_incidents_at_most_2": alarms <= 2,
        "cost_at_most_1s": result["seconds_per_window_p95"] is not None and result["seconds_per_window_p95"] <= 1.0,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

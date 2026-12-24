"""Fall models trained and judged on 5 s windows, the way the app judges video.

RULE, committed before any result of this script (docs/build/EXPERIMENTS.md F1):

* Data. Training and choosing: UR Fall, GMDCSA24 subjects 2 and 3, Le2i, and (when downloaded) MCFD; MEVA normal
  footage of the training cameras as negatives; synthetic clips and changed copies for training only.
  GMDCSA24 subjects 1 and 4 were a held-out set once and are not used. CAUCAFall is a development check only.
* Window labels come from the OmniFall segment annotations: a window is a fall if it holds at least half of a fall
  (or 1 s of it); a window that only shows a person already on the floor is left out; all others are normal.
* A clip is judged by its highest window, as the app raises an alert. Out-of-fold scores, leaving out one place at
  a time (Le2i scene, GMDCSA24 subject, UR, MCFD chute group).
* Threshold: flags at most 10% of the real normal clips out of fold AND raises nothing on the MEVA tuning camera.
* Choice: the candidate with the highest mean, over places, of recall on falls at that threshold.
* Adopt over the live model only if, at thresholds fixed as above, on CAUCAFall windows it either catches at least
  10 points more falls with no more false alarms, or has at least 10 points fewer false alarms while catching no
  fewer falls; AND it raises no more incidents than the live model on the held-out MEVA cameras.

    python scripts/night_falls.py --out outputs/experiments/2026-12-24_fall_windows/summary.json [--extra DIR ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.windows import window_bounds  # noqa: E402
from src.person.fall_classifier import load_fall_model, track_features  # noqa: E402
from src.person.fall_rich import rich_features  # noqa: E402
from src.person.fall_tcn import Net, TcnModel, augment, channels, save, steps  # noqa: E402
from src.person.pose_rules import load_pose_rules_config  # noqa: E402

LABELS = ROOT / "cache/omnifall"
KP = ROOT / "cache/distress_keypoints"
MEVA = ROOT / "cache/alarms/meva"
CAMERAS = {"train": ("G419", "G421"), "tune": ("G420",), "heldout": ("G423", "G330")}
LIVE_MODEL, LIVE_THRESHOLD = ROOT / "cache/demo_models/fall_classifier.joblib", 0.649966
FALL, FALLEN = "1", "2"
MERGE_S, CLIP_BUDGET = 30.0, 0.10


def segments(name: str) -> dict[str, list[tuple[str, float, float]]]:
    out: dict[str, list[tuple[str, float, float]]] = {}
    path = LABELS / f"{name}.csv"
    if path.is_file():
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh):
                out.setdefault(r["path"], []).append((r["label"], float(r["start"]), float(r["end"])))
    return out


def window_label(marks: list[tuple[str, float, float]], start: float, end: float) -> int | None:
    """1 fall, 0 normal, None: leave out (only the aftermath, or only a sliver of the fall)."""
    overlap = lambda a, b: max(0.0, min(end, b) - max(start, a))
    falls = [(overlap(a, b), b - a) for label, a, b in marks if label == FALL]
    if any(o > 0 and o >= min(0.5 * length, 1.0) for o, length in falls):
        return 1
    if any(o > 0.2 for o, _ in falls) or sum(overlap(a, b) for label, a, b in marks if label == FALLEN) >= 0.5:
        return None
    return 0


def windows_of(tracks: list, fps: float, cfg: dict) -> list[dict]:
    """Every (track, window) the app would judge."""
    frames = len(tracks[0]) if len(tracks) else 0
    out = []
    for track in tracks:
        k = np.asarray(track, dtype=np.float32)
        for start, end in window_bounds(frames, fps) if frames else []:
            w = k[start:end]
            base = track_features(w, fps, cfg)
            s = steps(w, fps)
            x = channels(s, cfg["conf_min"])
            if base is None and x is None:
                continue
            out.append({"start": start / fps, "end": end / fps, "steps": s, "x": x, "base": base,
                        "rich": None if base is None else np.nan_to_num(rich_features(w, fps, cfg))})
    return out


def clip(name: str, place: str, label: int, tracks: list, fps: float, marks: list | None, cfg: dict) -> dict:
    ws = windows_of(tracks, fps, cfg)
    # the label of a clip describes one person: of several tracks in a time window, the most visible one
    best: dict[float, dict] = {}
    for w in ws:
        seen = int((w["steps"][..., 2] >= cfg["conf_min"]).sum())
        if seen > best.get(w["start"], {}).get("seen", -1):
            best[w["start"]] = {**w, "seen": seen}
    train = []
    for w in best.values():
        if marks is not None:
            y = window_label(marks, w["start"], w["end"])
        else:  # no segment labels: trust the clip label only if the clip is one window, or the clip is normal
            y = 0 if label == 0 else 1 if len(best) == 1 else None
        if y is not None:
            train.append((w, y))
    return {"name": name, "place": place, "label": label, "windows": ws, "train": train}


def local_clips(cfg: dict) -> list[dict]:
    """UR Fall, GMDCSA24 (subjects 2, 3), Le2i and CAUCAFall from the keypoint files already on this Mac."""
    with (ROOT / "cache/distress/clips/manifest.csv").open(newline="") as fh:
        manifest = {r["clip"]: r for r in csv.DictReader(fh)}
    gm, le2i, cauca = segments("GMDCSA24"), segments("le2i"), segments("caucafall")
    out = []
    for f in sorted((KP / "fall_tuning").glob("*.json")):
        c = json.loads(f.read_text())
        row = manifest[c["path"]]
        marks, place = None, "urfd"
        if row["source"] == "gmdcsa24":
            if row["subject"] in ("1", "4"):
                continue
            parts = Path(row["original"]).parts
            marks = gm.get(f"Subject_{row['subject']}/{parts[-2]}/{Path(parts[-1]).stem}")
            place = f"gmdcsa_s{row['subject']}"
        out.append(clip(c["path"], place, int(c["label"]), c["tracks"], c["fps"], marks, cfg))
    for f in sorted((KP / "le2i").glob("*.json")):
        c = json.loads(f.read_text())
        parts = Path(c["path"]).parts
        scene = next(p for p in parts if p.startswith(("Coffee", "Home", "Office", "Lecture")))
        number = re.search(r"\((\d+)\)", parts[-1])
        marks = le2i.get(f"{scene}/video_{number.group(1)}") if number else None
        out.append(clip(c["path"], f"le2i_{scene.split('_')[0]}", int(c["label"]), c["tracks"], c["fps"], marks, cfg))
    for f in sorted((KP / "cauca").glob("*.json")):
        c = json.loads(f.read_text())
        stem = Path(c["path"]).stem
        marks = next((v for k, v in cauca.items() if k.split("/")[-1] == stem), None)
        out.append(clip(c["path"], "cauca", int(c["label"]), c["tracks"], c["fps"], marks, cfg))
    return out


def extra_clips(folder: Path, cfg: dict) -> tuple[list[dict], list[dict], list[tuple[dict, int]]]:
    """(labelled real clips, MEVA negative videos, synthetic training windows) from one night_keypoints.py output."""
    source = json.loads((folder / "index.json").read_text())["source"]
    marks = segments("mcfd" if source == "mcfd" else "of-syn")
    real, meva, synth = [], [], []
    for f in sorted(folder.glob("*.npz")):
        d = np.load(f)
        name, tracks, fps = str(d["name"]), d["tracks"].astype(np.float32), float(d["fps"])
        if source == "mcfd":
            fps = 30.0  # the copies' headers say 120; the cameras ran at 30, and the label times only fit 30
        if source == "mcfd":
            if name not in marks:
                continue
            chute = int(re.search(r"\d+", name).group())
            label = int(any(m[0] == FALL for m in marks[name]))
            real.append(clip(f"mcfd/{name}", f"mcfd_{chute % 4}", label, tracks, fps, marks[name], cfg))
        elif source == "ofsyn":
            if name in marks:
                synth += clip(name, "synthetic", 0, tracks, fps, marks[name], cfg)["train"]
        elif source == "meva-train":
            meva.append({"name": name, "windows": windows_of(list(tracks), fps, cfg)})
        else:
            raise ValueError(f"{source} is a locked or unknown source; it must not be used here")
    return real, meva, synth


def meva_videos(role: str, cfg: dict) -> tuple[list[list[dict]], float]:
    videos, seconds = [], 0.0
    for f in sorted(MEVA.glob("*.json")):
        if any(c in f.name for c in CAMERAS[role]):
            c = json.loads(f.read_text())
            seconds += c["num_frames"] / c["fps"]
            videos.append(windows_of(c["tracks"], c["fps"], cfg))
    return videos, seconds / 3600


# ---------------------------------------------------------------- the three kinds of model

def fit_tcn(windows: list[tuple[dict, int]], conf: float, seeds: tuple[int, ...] = (0, 1, 2), epochs: int = 25,
            copies: bool = True) -> TcnModel:
    states = []
    y_all = np.array([y for _, y in windows], dtype=np.float32)
    keep = [i for i, (w, _) in enumerate(windows) if w["x"] is not None]
    plain = np.stack([windows[i][0]["x"] for i in keep])
    y = torch.from_numpy(y_all[keep])
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net()
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
        weight = torch.tensor(float(np.clip((y == 0).sum() / max(float((y == 1).sum()), 1), 1, 6)))
        # with a lot of data, fewer passes: about the same number of weight updates either way
        passes = int(np.clip(round(epochs * 2500 / len(keep)), 6, epochs))
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=passes * ((len(keep) + 63) // 64))
        for _ in range(passes):
            net.train()
            order = rng.permutation(len(keep))
            for a in range(0, len(order), 64):
                batch = order[a:a + 64]
                xs = []
                for j in batch:
                    x = None
                    if copies and rng.random() < 0.7:
                        x = channels(augment(windows[keep[j]][0]["steps"], rng), conf)
                    xs.append(plain[j] if x is None else x)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(np.stack(xs))),
                                                                           y[batch], pos_weight=weight)
                opt.zero_grad(), loss.backward(), opt.step(), schedule.step()
        states.append(net.eval().state_dict())
    return TcnModel(states)


def fit_forest(kind: str, windows: list[tuple[dict, int]]) -> Any:
    from sklearn.ensemble import ExtraTreesClassifier

    rows = [(w[kind], y) for w, y in windows if w[kind] is not None]
    model = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42,
                                 n_jobs=-1).fit(np.stack([r for r, _ in rows]), np.array([y for _, y in rows]))
    model.n_jobs = 1  # many tiny predictions: one core is far faster
    return model


def scores(model: Any, kind: str, windows: list[dict]) -> np.ndarray:
    """Fall probability of each window under one model; 0 where the model cannot judge."""
    out = np.zeros(len(windows))
    key = "x" if kind == "tcn" else kind
    at = [i for i, w in enumerate(windows) if w[key] is not None]
    if at:
        x = np.stack([windows[i][key] for i in at])
        out[at] = model.probabilities(x) if kind == "tcn" else model.predict_proba(x)[:, 1]
    return out


def incidents(windows: list[dict], p: np.ndarray, threshold: float) -> int:
    last, count = None, 0
    for end in sorted(w["end"] for w, v in zip(windows, p) if v >= threshold):
        count += last is None or end - last >= MERGE_S
        last = end
    return int(count)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="night_keypoints.py outputs: mcfd, ofsyn, meva-train")
    ap.add_argument("--save", default="cache/night/fall_tcn.joblib")
    a = ap.parse_args()
    torch.set_num_threads(4)
    cfg = load_pose_rules_config()
    conf = cfg["conf_min"]
    clips = local_clips(cfg)
    negatives = [(w, 0) for video in meva_videos("train", cfg)[0] for w in video]
    synth: list[tuple[dict, int]] = []
    extra_meva: list[dict] = []
    for folder in a.extra:
        real, meva, fake = extra_clips(Path(folder), cfg)
        clips += real
        extra_meva += meva
        synth += fake
    negatives += [(w, 0) for video in extra_meva for w in video["windows"]]
    dev = [c for c in clips if c["place"] != "cauca"]
    cauca = [c for c in clips if c["place"] == "cauca"]
    places = sorted({c["place"] for c in dev})
    tune, tune_hours = meva_videos("tune", cfg)
    held, held_hours = meva_videos("heldout", cfg)
    tune_windows = [w for v in tune for w in v]
    count = lambda rows: {"windows": len(rows), "falls": int(sum(y for _, y in rows))}
    data = {"places": {p: {"clips": sum(c["place"] == p for c in dev),
                           "fall_clips": sum(c["place"] == p and c["label"] for c in dev),
                           **count([r for c in dev if c["place"] == p for r in c["train"]])} for p in places},
            "meva_negative_windows": len(negatives), "synthetic": count(synth)}
    print(json.dumps(data), flush=True)

    def train_rows(left_out: str | None) -> list[tuple[dict, int]]:
        return [r for c in dev if c["place"] != left_out for r in c["train"]]

    candidates = {"forest_base": ("base", lambda rows: fit_forest("base", rows), False),
                  "forest_rich": ("rich", lambda rows: fit_forest("rich", rows), False),
                  "tcn": ("tcn", lambda rows: fit_tcn(rows, conf), False)}
    if synth:
        candidates |= {"forest_rich+synth": ("rich", lambda rows: fit_forest("rich", rows), True),
                       "tcn+synth": ("tcn", lambda rows: fit_tcn(rows, conf), True)}
    table, fitted = [], {}
    for name, (kind, fit, with_synth) in candidates.items():
        more = negatives + (synth if with_synth else [])
        oof: dict[str, float] = {}
        for place in places:
            model = fit(train_rows(place) + more)
            for c in dev:
                if c["place"] == place:
                    oof[c["name"]] = float(scores(model, kind, c["windows"]).max(initial=0.0))
        final = fit(train_rows(None) + more)
        normal = np.sort([oof[c["name"]] for c in dev if not c["label"]])[::-1]
        t_clips = float(np.nextafter(normal[int(CLIP_BUDGET * len(normal))], 2.0))
        t_meva = float(np.nextafter(scores(final, kind, tune_windows).max(initial=0.0), 2.0))
        threshold = max(t_clips, t_meva)
        recall = {p: float(np.mean([oof[c["name"]] >= threshold for c in dev if c["place"] == p and c["label"]]))
                  for p in places if any(c["label"] for c in dev if c["place"] == p)}
        table.append({"candidate": name, "kind": kind, "threshold": threshold,
                      "threshold_from": "MEVA tuning" if t_meva >= t_clips else "normal clips",
                      "mean_recall_over_places": float(np.mean(list(recall.values()))), "recall_by_place": recall,
                      "false_alarm_rate_oof": float(np.mean([oof[c["name"]] >= threshold for c in dev
                                                             if not c["label"]]))})
        fitted[name] = final
        print(json.dumps(table[-1]), flush=True)

    best = max(table, key=lambda r: r["mean_recall_over_places"])
    live = load_fall_model(LIVE_MODEL)

    def check(model: Any, kind: str, threshold: float) -> dict:
        s = np.array([scores(model, kind, c["windows"]).max(initial=0.0) for c in cauca])
        y = np.array([c["label"] for c in cauca])
        alarms = sum(incidents(v, scores(model, kind, v), threshold) for v in held)
        return {"threshold": threshold, "cauca_recall": float((s[y == 1] >= threshold).mean()),
                "cauca_false_alarm_rate": float((s[y == 0] >= threshold).mean()), "cauca_falls": int(y.sum()),
                "cauca_normals": int((1 - y).sum()), "heldout_incidents": alarms,
                "heldout_hours": round(held_hours, 3)}

    old = check(live["model"], "base", LIVE_THRESHOLD)
    new = check(fitted[best["candidate"]], best["kind"], best["threshold"])
    more = new["cauca_recall"] - old["cauca_recall"]
    fewer = old["cauca_false_alarm_rate"] - new["cauca_false_alarm_rate"]
    passes = bool(((more >= 0.10 - 1e-9 and fewer >= -1e-9) or (fewer >= 0.10 - 1e-9 and more >= -1e-9))
                  and new["heldout_incidents"] <= old["heldout_incidents"])
    result = {"data_source": "UR Fall, GMDCSA24 s2-3, Le2i, MCFD if given (choosing); CAUCAFall (development check); "
                             "MEVA by camera (normal footage); synthetic for training only",
              "data": data, "extra": a.extra, "candidates": table, "chosen": best["candidate"], "live": old,
              "new": new, "exploratory_all_on_cauca": {r["candidate"]: check(fitted[r["candidate"]], r["kind"],
                                                                            r["threshold"]) for r in table},
              "decision": "adopt" if passes else "keep the live model"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    model = fitted[best["candidate"]]
    if best["kind"] == "tcn":
        save(a.save, model, best["threshold"])
    else:
        import joblib

        joblib.dump({"model": model, "threshold": best["threshold"], "features": best["kind"]},
                    a.save.replace(".joblib", f"_{best['kind']}.joblib"))
    print(json.dumps({k: result[k] for k in ("chosen", "live", "new", "decision")}, indent=1))


if __name__ == "__main__":
    main()

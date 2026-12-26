"""Unusual behaviour for one camera: learn normal poses, score how far a person is from them (mission S6).

    python scripts/mission_pose_anomaly.py extract --videos cache/locked/shop --out cache/mission/mnnit_pose
    python scripts/mission_pose_anomaly.py mnnit --poses cache/mission/mnnit_pose --out outputs/.../mnnit.json
    python scripts/mission_pose_anomaly.py poselift --data DIR --out FILE      # LOCKED test: Sprint 8, once
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RATE, LENGTH, STRIDE, DIMS, K, SEED = 12.0, 24, 6, 32, 5, 42


def features(track: np.ndarray) -> np.ndarray:
    """[windows, LENGTH * 34] from one person's [frames, 17, 3] keypoints sampled RATE times a second."""
    out = []
    for start in range(0, len(track) - LENGTH + 1, STRIDE):
        w = track[start:start + LENGTH]
        seen = w[..., 2] >= 0.3
        if seen[:, [5, 6, 11, 12]].mean() < 0.5:
            continue  # hardly any torso: nothing to say about this window
        hips = w[:, [11, 12], :2].mean(1)
        shoulders = w[:, [5, 6], :2].mean(1)
        torso = float(np.median(np.linalg.norm(shoulders - hips, axis=1)))
        if torso < 4:
            continue
        xy = (w[..., :2] - hips.mean(0)) / torso
        xy[~seen] = (w[..., :2].mean(1, keepdims=True).repeat(17, 1)[~seen] - hips.mean(0)) / torso
        out.append(np.clip(xy, -5, 5).reshape(-1))
    return np.array(out, np.float32).reshape(-1, LENGTH * 34)


class Normal:
    """What people usually do in front of one camera."""

    def __init__(self, windows: np.ndarray) -> None:
        self.pca = PCA(min(DIMS, len(windows) - 1), random_state=SEED).fit(windows)
        self.near = NearestNeighbors(n_neighbors=min(K, len(windows))).fit(self.pca.transform(windows))

    def score(self, windows: np.ndarray) -> np.ndarray:
        if not len(windows):
            return np.zeros(0)
        return self.near.kneighbors(self.pca.transform(windows))[0].mean(1)


def extract(videos: Path, out: Path) -> None:
    from src.frontend.tracks import deepsort_tracker, yolo_pose_detector
    from src.live.tracklog import step_tracker

    detector = yolo_pose_detector(str(ROOT / "weights/yolov8n-pose.pt"), "mps")
    out.mkdir(parents=True, exist_ok=True)
    for video in sorted(videos.rglob("*.mp4")):
        target = out / f"{video.parent.name}__{video.stem}.npz"
        if target.is_file():
            continue
        cap, tracker, tracks = cv2.VideoCapture(str(video)), deepsort_tracker(), {}
        fps, i, taken = cap.get(cv2.CAP_PROP_FPS) or 30.0, 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i / fps >= taken / RATE:
                people, confirmed = step_tracker(tracker, frame, detector(frame))
                for k, value in people.items():
                    if k in confirmed:
                        tracks.setdefault(str(k), {})[taken] = np.asarray(value[1], np.float32)
                taken += 1
            i += 1
        cap.release()
        arrays = {}
        for k, frames in tracks.items():
            series = np.zeros((max(frames) - min(frames) + 1, 17, 3), np.float32)
            for j, points in frames.items():
                series[j - min(frames)] = points
            arrays[k] = series
        np.savez_compressed(target, **arrays)
        print(target.name, len(arrays), flush=True)


def load_clip(path: Path) -> np.ndarray:
    z = np.load(path)
    parts = [features(z[k]) for k in z.files]
    return np.concatenate(parts) if parts else np.zeros((0, LENGTH * 34), np.float32)


def mnnit(poses: Path, out: Path) -> None:
    clips = {p: load_clip(p) for p in sorted(poses.glob("*.npz"))}
    normal = [p for p in clips if p.name.startswith("normal")]
    theft = [p for p in clips if p.name.startswith("shoplift")]
    order = np.random.default_rng(SEED).permutation(len(normal))
    normal_scores, theft_scores = [], []
    for fold in range(5):
        held = {normal[i] for i in order[fold::5]}
        model = Normal(np.concatenate([clips[p] for p in normal if p not in held]))
        normal_scores += [model.score(clips[p]).max(initial=0) for p in held]
        theft_scores.append([model.score(clips[p]).max(initial=0) for p in theft])
    theft_mean = np.mean(theft_scores, axis=0)
    y = [0] * len(normal_scores) + [1] * len(theft_mean)
    s = np.concatenate([normal_scores, theft_mean])
    limit = float(np.quantile(normal_scores, 0.95))
    result = {"data_source": "MNNIT Shoplifting 2022 (staged, one lab shop; development only, seen before)",
              "normal_clips": len(normal), "theft_clips": len(theft), "auc": float(roc_auc_score(y, s)),
              "caught_at_5pct_false": float(np.mean(theft_mean > limit)),
              "clips_without_a_person": int(sum(not len(v) for v in clips.values())),
              "settings": {"rate": RATE, "length": LENGTH, "stride": STRIDE, "dims": DIMS, "k": K}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def poselift_tracks(path: Path) -> dict[str, tuple[np.ndarray, int]]:
    """{person: ([frames, 17, 3] at RATE, first frame)} from a PoseLift JSON file (30 frames a second)."""
    data = json.loads(path.read_text())
    step = int(round(30 / RATE))
    out = {}
    for person, frames in data.items():
        numbers = sorted(int(f) for f in frames)
        series = np.zeros(((numbers[-1] - numbers[0]) // step + 1, 17, 3), np.float32)
        for f in numbers:
            if (f - numbers[0]) % step == 0:
                series[(f - numbers[0]) // step] = np.asarray(frames[str(f) if str(f) in frames else f]["keypoints"],
                                                              np.float32).reshape(17, 3)
        out[person] = (series, numbers[0])
    return out


def poselift(data: Path, out: Path) -> None:
    train = [features(s) for p in sorted((data / "pose/train").glob("*.json")) for s, _ in poselift_tracks(p).values()]
    model = Normal(np.concatenate(train))
    labels, scores = [], []
    step = int(round(30 / RATE))
    for path in sorted((data / "pose/test").glob("*.json")):
        stem = "_".join(path.stem.split("_")[:2])
        truth = data / "gt/test_frame_mask" / f"{stem}.npy"  # one label file per test video, same camera and clip numbers
        gt = np.load(truth, allow_pickle=False).astype(int).ravel()
        frame = np.zeros(len(gt))
        for series, first in poselift_tracks(path).values():
            for j, start in enumerate(range(0, len(series) - LENGTH + 1, STRIDE)):
                got = features(series[start:start + LENGTH])
                if len(got):
                    a = first + start * step
                    frame[a:a + LENGTH * step] = np.maximum(frame[a:a + LENGTH * step], model.score(got)[0])
        labels.append(gt)
        scores.append(frame)
    y, s = np.concatenate(labels), np.concatenate(scores)
    result = {"data_source": "PoseLift test (LOCKED; staged thefts, one US store, pose only)", "videos": len(labels),
              "frames": int(len(y)), "theft_frames": int(y.sum()), "frame_auc": float(roc_auc_score(y, s)),
              "frames_caught_at_5pct_false": float((s[y == 1] > np.quantile(s[y == 0], 0.95)).mean())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "mnnit", "poselift"])
    ap.add_argument("--videos", type=Path)
    ap.add_argument("--poses", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.stage == "extract":
        extract(a.videos, a.out)
    elif a.stage == "mnnit":
        mnnit(a.poses, a.out)
    else:
        poselift(a.data, a.out)


if __name__ == "__main__":
    main()

"""Synthetic fall-training data in keypoint space (COCO-17). For TRAINING experiments only, never for accuracy.

Two kinds:
* `augment`: a varied copy of a REAL track (mirrored, tilted camera, other speed, jitter, hidden joints);
* `synthetic_clip`: a stick figure in 3D that falls or does everyday things, seen by a camera high up.

The stick figure is a simplification (rigid limbs, smooth motion, guessed pose-model noise), so a model that
does well on it may still fail on real people.
"""
from __future__ import annotations

from typing import Any

import numpy as np

FPS, SECONDS = 30.0, 10.0
FALLS = ("fall_forward", "fall_backward", "fall_side", "fall_chair")
NORMALS = ("walk", "stand", "sit", "bend", "kneel", "squat", "lie_down")
_MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
_LEGS = [13, 14, 15, 16]

# Poses as angles in degrees: trunk lean, thigh from hanging down, knee bend, arm from hanging down.
STAND = (0.0, 0.0, 0.0, 5.0)
SIT = (5.0, 85.0, 90.0, 20.0)
BEND = (90.0, 15.0, 30.0, 80.0)
KNEEL = (10.0, 5.0, 130.0, 20.0)
SQUAT = (35.0, 100.0, 135.0, 60.0)
FLOOR_SIT = (0.0, 90.0, 5.0, 20.0)
LYING = (-90.0, 90.0, 5.0, 0.0)


def augment(track: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A varied copy of one track (T, 17, 3). Unseen joints (confidence 0) stay unseen."""
    t = np.asarray(track, dtype=np.float64).copy()
    speed = rng.uniform(0.8, 1.25)  # nearest-frame resampling keeps unseen joints unmixed
    index = np.minimum((np.arange(int(len(t) / speed)) * speed).round().astype(int), len(t) - 1)
    t = t[index]
    seen = t[..., 2] > 0
    if not seen.any():
        return t
    centre = t[..., :2][seen].mean(0)
    xy = t[..., :2] - centre
    if rng.random() < 0.5:
        xy[..., 0] *= -1
        xy, t[..., 2], seen = xy[:, _MIRROR], t[:, _MIRROR, 2], seen[:, _MIRROR]
    roll = np.radians(rng.uniform(-8, 8))
    squash, shear = rng.uniform(0.7, 1.05), rng.uniform(-0.15, 0.15)  # a higher or off-axis camera
    matrix = np.array([[np.cos(roll), -np.sin(roll)], [np.sin(roll), np.cos(roll)]]) @ np.array([[1, shear], [0, squash]])
    xy = xy @ matrix.T
    size = np.median([np.ptp(f[v, 1]) for f, v in zip(xy, seen) if v.sum() >= 2] or [100.0])
    xy += rng.normal(0, 0.008 * size, xy.shape)
    t[..., :2] = np.where(seen[..., None], xy + centre, t[..., :2])
    t[..., 2] *= rng.random(t.shape[:2]) > 0.03
    if rng.random() < 0.4:  # legs hidden for a while, as behind furniture
        start = rng.integers(0, max(len(t) - 1, 1))
        t[start:start + rng.integers(int(FPS), int(4 * FPS)), _LEGS, 2] = 0.0
    return t


def _keyframes(action: str, rng: np.random.Generator) -> list[tuple[float, tuple[float, ...], float]]:
    """(time, pose, whole-body tip angle) points of one action; the start time and speed are random."""
    t0 = rng.uniform(1.0, 5.0)
    if action.startswith("fall"):
        down = t0 + rng.uniform(0.5, 1.2)
        start = SIT if action == "fall_chair" else STAND
        end = (rng.uniform(0, 30), rng.uniform(0, 60), rng.uniform(5, 90), rng.uniform(-60, 120))
        if action == "fall_chair":
            end = LYING
        return [(0, start, 0), (t0, start, 0), (down, end, 0 if action == "fall_chair" else 88), (SECONDS, end, 0 if action == "fall_chair" else 90)]
    if action in ("walk", "stand"):
        return [(0, STAND, 0), (SECONDS, STAND, 0)]
    if action == "lie_down":
        slow = rng.uniform(1.2, 2.5)
        return [(0, STAND, 0), (t0, STAND, 0), (t0 + slow, FLOOR_SIT, 0), (t0 + 2 * slow, LYING, 0), (SECONDS, LYING, 0)]
    low = {"sit": SIT, "bend": BEND, "kneel": KNEEL, "squat": SQUAT}[action]
    go, hold = rng.uniform(0.6, 2.0), rng.uniform(0.5, 3.0)
    return [(0, STAND, 0), (t0, STAND, 0), (t0 + go, low, 0), (t0 + go + hold, low, 0), (t0 + 2 * go + hold, STAND, 0),
            (SECONDS + 9, STAND, 0)]


def _body(pose: np.ndarray, size: float) -> np.ndarray:
    """17 joints (x forward, y up, z right) of one pose, standing on the floor at the origin."""
    trunk, thigh, knee, arm = np.radians(pose)
    hang = lambda a: np.array([np.sin(a), -np.cos(a), 0.0])  # direction of a limb that hangs at angle a
    up = np.array([np.sin(trunk), np.cos(trunk), 0.0])
    to_knee, to_ankle = 0.44 * hang(thigh), 0.43 * hang(thigh - knee)
    pelvis = np.array([-(to_knee[0] + to_ankle[0]), max(-to_knee[1], -to_knee[1] - to_ankle[1]) + 0.08, 0.0])
    neck, side = pelvis + 0.52 * up, np.array([0.0, 0.0, 1.0])
    head = neck + 0.22 * up
    ahead = np.array([np.cos(trunk), -np.sin(trunk), 0.0])
    joints = np.zeros((17, 3))
    joints[0] = head + 0.10 * ahead
    for s, eye, ear, sh, el, wr, hip, kn, an in ((-1, 1, 3, 5, 7, 9, 11, 13, 15), (1, 2, 4, 6, 8, 10, 12, 14, 16)):
        joints[eye] = joints[0] + 0.03 * up + 0.035 * s * side
        joints[ear] = head + 0.075 * s * side
        joints[sh] = neck + 0.19 * s * side
        joints[el] = joints[sh] + 0.30 * hang(arm)
        joints[wr] = joints[el] + 0.27 * hang(arm * 1.2)
        joints[hip] = pelvis + 0.11 * s * side
        joints[kn] = joints[hip] + to_knee
        joints[an] = joints[kn] + to_ankle
    return joints * size


def synthetic_clip(action: str, rng: np.random.Generator) -> dict[str, Any]:
    """One 10 s clip of one person, in the same form as the cached keypoint files."""
    keys = _keyframes(action, rng)
    times = np.arange(int(FPS * SECONDS)) / FPS
    knots = np.array([k[0] for k in keys])
    at = np.clip(np.searchsorted(knots, times, side="right") - 1, 0, len(keys) - 2)
    s = np.clip((times - knots[at]) / np.maximum(knots[at + 1] - knots[at], 1e-6), 0, 1)
    fall = action.startswith("fall")
    s = s ** 2 if fall else s * s * (3 - 2 * s)  # falls speed up; other movements start and end gently
    size, heading = rng.uniform(0.9, 1.1), rng.uniform(0, 2 * np.pi)
    tip_axis = {"fall_backward": np.pi, "fall_side": np.pi / 2 * rng.choice([-1, 1])}.get(action, 0.0)
    step_rate, stride = rng.uniform(1.4, 2.0), rng.uniform(18, 30)
    world = np.zeros((len(times), 17, 3))
    for f, (i, u) in enumerate(zip(at, s)):
        pose = (1 - u) * np.array(keys[i][1]) + u * np.array(keys[i + 1][1])
        tip = np.radians((1 - u) * keys[i][2] + u * keys[i + 1][2])
        joints = _body(pose, size)
        if action == "walk":
            swing = stride * np.sin(np.pi * step_rate * times[f])
            for sign, chain in ((-1, (13, 15)), (1, (14, 16))):
                for reach, j in zip((0.44, 0.87), chain):
                    joints[j, 0] += sign * reach * size * np.sin(np.radians(swing))
            joints[:, 0] += 0.4 * (times[f] - SECONDS / 2)
        d = np.array([np.cos(tip_axis), 0.0, np.sin(tip_axis)])  # direction the body tips towards
        along, height = joints @ d, joints[:, 1].copy()
        joints += np.outer(along * (np.cos(tip) - 1) + height * np.sin(tip), d)
        joints[:, 1] = np.maximum(height * np.cos(tip) - along * np.sin(tip), 0.05)
        c, q = np.cos(heading), np.sin(heading)
        world[f] = joints @ np.array([[c, 0, -q], [0, 1, 0], [q, 0, c]])
    return {"tracks": [_project(world, rng)], "fps": FPS, "label": int(fall), "action": action}


def _project(world: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(T, 17, 3) pixel keypoints from a tilted pinhole camera, with noise and missed joints."""
    camera = np.array([0.0, rng.uniform(2.0, 3.0), -rng.uniform(3.5, 7.0)])
    look = np.array([0.0, 0.8, 0.0]) - camera
    look /= np.linalg.norm(look)
    right = np.cross([0.0, 1.0, 0.0], look)
    right /= np.linalg.norm(right)
    down = np.cross(right, look)
    rel = world - camera
    focal, depth = rng.uniform(600, 900), rel @ look
    xy = np.stack([rel @ right, rel @ down], -1) * (focal / depth)[..., None] + np.array([640.0, 360.0])
    height = 1.7 * focal / np.median(depth)
    xy += rng.normal(0, 0.012 * height, xy.shape) + rng.normal(0, 0.006 * height, (1, 17, 2))
    conf = np.full(xy.shape[:2], 0.9)
    conf[rng.random(conf.shape) < 0.04] = 0.0
    far = depth > depth.mean(1, keepdims=True) + 0.12  # the far side of the body is often hidden
    conf[far & (rng.random(conf.shape) < 0.3)] = 0.0
    conf[(np.abs(xy - [640, 360]) > [640, 360]).any(-1)] = 0.0
    return np.concatenate([xy, conf[..., None]], -1)

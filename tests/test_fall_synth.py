"""The synthetic fall data must have the shape and the motion it claims."""
import numpy as np

from src.person.fall_synth import FALLS, NORMALS, augment, synthetic_clip


def hips_drop(track: np.ndarray) -> float:
    """How far down the picture the hips moved, in body heights of the first second."""
    seen = track[:, 11:13, 2] > 0
    y = np.where(seen, track[:, 11:13, 1], np.nan)
    start = track[:30]
    height = np.median([np.ptp(f[f[:, 2] > 0, 1]) for f in start])
    return float((np.nanmedian(y[-30:]) - np.nanmedian(y[:30])) / height)


def test_clips_have_the_keypoint_shape_and_labels() -> None:
    for action in FALLS + NORMALS:
        clip = synthetic_clip(action, np.random.default_rng(1))
        assert clip["tracks"][0].shape == (300, 17, 3)
        assert np.isfinite(clip["tracks"][0]).all()
        assert clip["label"] == int(action in FALLS)


def test_a_standing_fall_drops_the_hips_and_standing_does_not() -> None:
    for seed in range(5):
        fall = synthetic_clip("fall_side", np.random.default_rng(seed))["tracks"][0]
        stand = synthetic_clip("stand", np.random.default_rng(seed))["tracks"][0]
        assert hips_drop(fall) > 0.2
        assert abs(hips_drop(stand)) < 0.05


def test_augment_keeps_unseen_joints_unseen_and_leaves_the_input_alone() -> None:
    track = synthetic_clip("sit", np.random.default_rng(0))["tracks"][0]
    track[:, 0, 2] = 0.0
    before = track.copy()
    out = augment(track, np.random.default_rng(3))
    assert np.array_equal(track, before)
    assert out.shape[1:] == (17, 3)
    assert not out[:, 0, 2].any()  # the nose maps to itself when mirrored

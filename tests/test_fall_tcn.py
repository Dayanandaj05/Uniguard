"""The temporal fall model's input preparation and the window labels it is trained on."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from night_falls import window_label  # noqa: E402
from src.person.fall_tcn import CHANNELS, STEPS, Net, TcnModel, augment, channels, steps  # noqa: E402


def person(frames: int, scale: float = 1.0, shift: float = 0.0) -> np.ndarray:
    k = np.zeros((frames, 17, 3), dtype=np.float32)
    k[..., 2] = 0.9
    k[:, :, 0] = np.linspace(-5, 5, 17)
    k[:, :, 1] = np.linspace(0, 100, 17)
    k[..., :2] = k[..., :2] * scale + shift
    return k


def test_input_does_not_depend_on_position_size_or_frame_rate():
    a = channels(steps(person(150), 30.0), 0.3)
    b = channels(steps(person(75, scale=3.0, shift=400.0), 15.0), 0.3)
    assert a.shape == (CHANNELS, STEPS)
    assert np.allclose(a, b, atol=1e-4)


def test_unseen_body_is_not_judged():
    k = person(150)
    k[..., 2] = 0.0
    assert channels(steps(k, 30.0), 0.3) is None
    assert TcnModel([Net().state_dict()]).window_score(k, 30.0, {"conf_min": 0.3}) is None


def test_augmented_copy_keeps_shape_and_hides_missing_joints():
    s = steps(person(150), 30.0)
    out = augment(s, np.random.default_rng(1))
    assert out.shape == s.shape
    assert np.all(out[out[..., 2] <= 0] == 0)


def test_window_labels():
    marks = [("0", 0.0, 4.0), ("1", 4.0, 5.5), ("2", 5.5, 12.0)]
    assert window_label(marks, 2.5, 7.5) == 1  # holds the fall
    assert window_label(marks, 6.0, 11.0) is None  # only the person already down
    assert window_label(marks, 0.0, 3.5) == 0
    assert window_label(marks, 0.0, 4.4) is None  # a sliver of the fall

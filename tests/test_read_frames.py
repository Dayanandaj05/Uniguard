import cv2
import numpy as np

from src.features.runtime import read_frames


def _video(path, n=200):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(n):
        f = np.zeros((48, 64, 3), np.uint8)
        f[:, :, 0] = (i * 7) % 256
        f[10:20, 10 + (i % 40):20 + (i % 40)] = 255
        w.write(f)
    w.release()


def _sequential(path, indices):
    cap, out, i = cv2.VideoCapture(str(path)), {}, 0
    want = set(indices)
    while i <= max(indices):
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = f
        i += 1
    cap.release()
    return out


def test_seeking_returns_the_same_frames_as_decoding_from_the_start(tmp_path):
    _video(tmp_path / "v.mp4")
    idx = [3, 4, 5, 60, 61, 130, 199, 199, 10]   # out of order, repeated, and with gaps both small and large
    a, b = read_frames(tmp_path / "v.mp4", idx), _sequential(tmp_path / "v.mp4", idx)
    assert set(a) == set(b) == set(idx)
    assert all(np.array_equal(a[i], b[i]) for i in idx)


def test_indices_past_the_end_are_missing_not_an_error(tmp_path):
    _video(tmp_path / "v.mp4", 30)
    got = read_frames(tmp_path / "v.mp4", [5, 500])
    assert 5 in got and 500 not in got

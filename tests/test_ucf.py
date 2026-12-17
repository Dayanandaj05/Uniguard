"""UCF split parsing, segment sampling and the MIL head, on synthetic inputs."""

from __future__ import annotations

import numpy as np
import torch

from scripts.train_mil import MILHead, fit
from scripts.ucf_features import segment_indices, wanted


def test_wanted_keeps_chosen_classes_and_skips_big_normal_train() -> None:
    train = "Fighting/Fighting002_x264.mp4 Arson/Arson001_x264.mp4 Training-Normal-Videos-Part-1/N1.mp4"
    test = "Testing_Normal_Videos_Anomaly/Normal_Videos_003_x264.mp4 Assault/Assault010_x264.mp4"
    got = wanted(train, test)
    assert got == {"Fighting002_x264.mp4": ("train", "Fighting"), "Assault010_x264.mp4": ("test", "Assault"),
                   "Normal_Videos_003_x264.mp4": ("test", "Normal")}


def test_segments_cover_the_video_and_work_for_short_ones() -> None:
    idx = segment_indices(3200)
    assert idx.shape == (32, 16) and idx[0, 0] == 0 and idx[-1, -1] == 3199
    assert segment_indices(10).max() == 9


def test_mil_head_learns_a_single_informative_segment() -> None:
    rng = np.random.default_rng(0)
    y = np.arange(80) % 2
    X = rng.normal(0, 0.1, (80, 32, 8)).astype(np.float32)
    X[y == 1, 5, 0] += 3.0
    _, f1 = fit(torch.from_numpy(X), torch.from_numpy(y).long(), np.arange(60), np.arange(60, 80), 2, 0, epochs=250)
    assert f1 > 0.9 and MILHead(3, 8)(torch.zeros(2, 32, 8)).shape == (2, 3)


def test_range_file_lets_zipfile_read_one_member() -> None:
    import io
    import zipfile

    from scripts.ucf_normal import RangeFile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.bin", b"a" * 5000)
        z.writestr("b.bin", bytes(range(256)) * 40)
    data = buf.getvalue()
    f = io.BufferedReader(RangeFile(lambda s, e: data[s:e + 1], len(data)), 512)
    with zipfile.ZipFile(f) as z:
        assert z.read("b.bin") == bytes(range(256)) * 40

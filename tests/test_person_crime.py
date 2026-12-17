"""Track linking, cropping and the multiple-instance video score."""

from __future__ import annotations

import numpy as np
import torch

from scripts.train_person_crime import PersonCrime, threshold_for_false_alarms, video_probs
from src.experts.person_clips import crops, link


def test_link_keeps_two_people_apart_and_drops_blips() -> None:
    frames = [[[0, 0, 10, 20], [50, 0, 60, 20]] for _ in range(16)]
    frames[3] = frames[3] + [[90, 0, 99, 9]]
    tracks = link(frames)
    assert [tr[0] for tr in tracks] == [[0, 0, 10, 20], [50, 0, 60, 20]]
    out = crops([np.zeros((40, 100, 3), np.uint8)] * 16, tracks[0])
    assert out.shape == (16, 224, 224, 3)


def test_video_score_without_people_is_normal_and_threshold_bounds_false_alarms() -> None:
    model = PersonCrime().eval()
    feats = torch.zeros(4, 16, 1280)
    assert video_probs(model, feats, torch.zeros(4, dtype=torch.bool))[0] == 1
    p = video_probs(model, feats, torch.ones(4, dtype=torch.bool))
    assert abs(float(p.sum()) - 1) < 1e-5
    scores = np.linspace(0, 1, 101)
    t = threshold_for_false_alarms(scores, np.zeros(101, int))
    assert (scores >= t).mean() <= 0.07

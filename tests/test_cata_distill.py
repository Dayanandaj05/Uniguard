import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_cata_distill import decide, distill_loss, logit


def test_logit_is_finite_at_the_extremes():
    assert abs(logit(0.5)) < 1e-9 and logit(1.0) < 20 and logit(0.0) > -20


def test_loss_is_lower_when_student_matches_teacher():
    teacher = torch.tensor([4.0, -4.0])
    label = torch.tensor([1.0, 0.0])
    lab = torch.tensor([True, True])
    good = distill_loss(torch.tensor([4.0, -4.0]), teacher, label, lab)
    bad = distill_loss(torch.tensor([-4.0, 4.0]), teacher, label, lab)
    assert good < bad


def test_unlabelled_clips_use_only_the_teacher():
    teacher = torch.tensor([3.0, -3.0])
    same = distill_loss(torch.tensor([3.0, -3.0]), teacher, torch.zeros(2), torch.tensor([False, False]))
    flipped_labels = distill_loss(torch.tensor([3.0, -3.0]), teacher, torch.ones(2), torch.tensor([False, False]))
    assert float(same) == float(flipped_labels)


def test_rule_needs_all_three():
    assert decide(0.94, 0.93, 0.85)[0]
    assert not decide(0.94, 0.90, 0.85)[0]
    assert not decide(0.925, 0.95, 0.9)[0]
    assert not decide(0.94, 0.95, 0.80)[0]

"""Unit and synthetic-training tests for `ViolenceHead` and `train_model`."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from scripts.train_violence import train_model
from src.models.violence_head import VALID_VARIANTS, ViolenceHead
from tests.synthetic import make_synthetic_violence_data


@pytest.mark.parametrize("variant", VALID_VARIANTS)
@pytest.mark.parametrize("batch_size", [1, 4])
def test_violence_head_shapes_and_attention_sum(variant: str, batch_size: int) -> None:
    """All variants return expected logit and attention shapes."""
    model = ViolenceHead(variant=variant)
    model.eval()

    feats = torch.randn(batch_size, 16, 1280)
    motion = torch.rand(batch_size, 16)
    logits, attn = model(feats, motion)

    assert logits.shape == (batch_size,)
    if variant == "mean":
        assert attn is None
    else:
        assert attn is not None
        assert attn.shape == (batch_size, 16)
        assert torch.all(attn >= 0.0)
        assert torch.allclose(attn.sum(dim=1), torch.ones(batch_size), atol=1e-5)


def test_cata_output_changes_when_motion_changes() -> None:
    """Changing motion energy must alter both attention weights and logits in CATA."""
    torch.manual_seed(7)
    model = ViolenceHead(variant="cata")
    model.eval()

    feats = torch.randn(2, 16, 1280)
    motion_low = torch.zeros(2, 16)
    motion_spike = torch.zeros(2, 16)
    motion_spike[:, [2, 7, 13]] = 1.0

    logits_low, attn_low = model(feats, motion_low)
    logits_spike, attn_spike = model(feats, motion_spike)

    assert attn_low is not None and attn_spike is not None
    assert not torch.allclose(attn_low, attn_spike, atol=1e-6)
    assert not torch.allclose(logits_low, logits_spike, atol=1e-6)


@pytest.mark.parametrize("variant", VALID_VARIANTS)
def test_gradients_flow_through_all_parameters(variant: str) -> None:
    """Backward pass produces non-zero gradients for every trainable parameter."""
    torch.manual_seed(11)
    model = ViolenceHead(variant=variant)
    model.train()

    feats = torch.randn(4, 16, 1280, requires_grad=True)
    motion = torch.rand(4, 16)
    targets = torch.tensor([0.0, 1.0, 0.0, 1.0])

    logits, _ = model(feats, motion)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    loss.backward()

    assert feats.grad is not None
    assert torch.any(feats.grad != 0)
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.any(param.grad != 0), f"Zero gradient for {name}"


def test_param_count_ordering_and_invalid_variant() -> None:
    """`cata` has more parameters than `attn`, which has more than `mean`."""
    n_mean = ViolenceHead(variant="mean").param_count()
    n_attn = ViolenceHead(variant="attn").param_count()
    n_cata = ViolenceHead(variant="cata").param_count()

    assert 0 < n_mean < n_attn < n_cata
    with pytest.raises(ValueError, match="Unknown variant"):
        ViolenceHead(variant="invalid")  # type: ignore[arg-type]


def test_train_model_reaches_high_auc_on_synthetic_data(tmp_path: Path) -> None:
    """Sanity check: CATA trains on synthetic data and reaches val AUC > 0.9."""
    ds = make_synthetic_violence_data(num_groups=24, clips_per_group=4, seed=42)
    assert set(ds.groups_train.tolist()).isdisjoint(set(ds.groups_val.tolist()))

    summary = train_model(
        ds.X_train,
        ds.m_train,
        ds.y_train,
        ds.X_val,
        ds.m_val,
        ds.y_val,
        output_dir=tmp_path,
        variant="cata",
        seed=0,
        epochs=15,
        batch_size=16,
        lr=1e-3,
        patience=5,
        val_paths=ds.paths_val,
        data_source="synthetic_sanity_test",
        device="cpu",
    )

    assert summary["val_metrics"]["auc"] > 0.9
    assert summary["data_source"] == "synthetic_sanity_test"

    json_file = tmp_path / "e1_cata_seed0.json"
    csv_file = tmp_path / "preds_val_cata_seed0.csv"
    last_ckpt = tmp_path / "checkpoints" / "violence_cata_seed0_last.pt"
    best_ckpt = tmp_path / "checkpoints" / "violence_cata_seed0_best.pt"

    assert json_file.is_file()
    assert csv_file.is_file()
    assert last_ckpt.is_file()
    assert best_ckpt.is_file()

    saved_summary = json.loads(json_file.read_text(encoding="utf-8"))
    assert saved_summary["val_metrics"]["auc"] == pytest.approx(summary["val_metrics"]["auc"])

    with csv_file.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(ds.y_val)
    assert set(rows[0].keys()) == {"path", "label", "score"}

    # Resuming from existing checkpoints should finish cleanly without losing history.
    resumed = train_model(
        ds.X_train,
        ds.m_train,
        ds.y_train,
        ds.X_val,
        ds.m_val,
        ds.y_val,
        output_dir=tmp_path,
        variant="cata",
        seed=0,
        epochs=16,
        batch_size=16,
        lr=1e-3,
        patience=5,
        val_paths=ds.paths_val,
        data_source="synthetic_sanity_test",
        device="cpu",
    )
    assert resumed["val_metrics"]["auc"] > 0.9


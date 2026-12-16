"""Offline unit tests for `scripts/eval_videomae.py` using fake models & synthetic videos."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from scripts.eval_videomae import (
    read_uniform_video_frames,
    resolve_fight_label_id,
    run_eval_videomae,
    sanitize_model_id,
)
from src.common.paths import ReadOnlyDataRootError


def _write_synthetic_avi(path: Path, num_frames: int, brightness: int) -> None:
    """Create a tiny synthetic MJPG `.avi` video on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (64, 64))
    assert writer.isOpened(), f"Could not open VideoWriter for {path}"
    try:
        for t in range(num_frames):
            frame = np.full((64, 64, 3), fill_value=(brightness + t) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class _FakeVideoMAE(nn.Module):
    """Tiny deterministic stand-in for AutoModelForVideoClassification."""

    def __init__(self, id2label: dict[int, str], num_frames: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(id2label=id2label, num_frames=num_frames)
        self.dummy_param = nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        # Mean pixel brightness drives class-1 logit monotonically.
        b = pixel_values.shape[0]
        mean_val = pixel_values.reshape(b, -1).mean(dim=1)
        logits = torch.stack([1.0 - mean_val, mean_val], dim=1)
        return SimpleNamespace(logits=logits)


class _FakeProcessor:
    """Stand-in for VideoMAEImageProcessor converting clips to `[B, T, C, H, W]` tensors."""

    def __call__(self, videos: list[list[np.ndarray]], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        arr = np.stack([np.stack(clip, axis=0) for clip in videos], axis=0)  # [B, T, H, W, C]
        tensor = torch.from_numpy(arr).permute(0, 1, 4, 2, 3).float() / 255.0
        return {"pixel_values": tensor}


def test_resolve_fight_label_id_handles_unambiguous_and_stops_on_ambiguous() -> None:
    """Auto-detects clear Fight/Violence labels and refuses generic LABEL_0/LABEL_1."""
    assert resolve_fight_label_id({0: "NonFight", 1: "Fight"}) == 1
    assert resolve_fight_label_id({"0": "Violence", "1": "Normal"}) == 0

    with pytest.raises(ValueError, match="Cannot unambiguously determine"):
        resolve_fight_label_id({0: "LABEL_0", 1: "LABEL_1"})

    assert resolve_fight_label_id({0: "LABEL_0", 1: "LABEL_1"}, override=1) == 1


def test_read_uniform_video_frames_samples_and_pads_short_clips(tmp_path: Path) -> None:
    """Short clips repeat the last frame; longer clips sample uniformly."""
    short_vid = tmp_path / "short.avi"
    _write_synthetic_avi(short_vid, num_frames=5, brightness=20)
    short_frames = read_uniform_video_frames(short_vid, num_frames=16)
    assert len(short_frames) == 16
    assert np.array_equal(short_frames[4], short_frames[-1])

    long_vid = tmp_path / "long.avi"
    _write_synthetic_avi(long_vid, num_frames=32, brightness=40)
    long_frames = read_uniform_video_frames(long_vid, num_frames=16)
    assert len(long_frames) == 16


def test_run_eval_videomae_offline_with_fake_model(tmp_path: Path) -> None:
    """End-to-end VideoMAE eval writes model card, val/test CSVs, and run info JSON."""
    data_root = tmp_path / "data"
    out_dir = tmp_path / "results"
    split_csv = tmp_path / "rwf_split.csv"

    val_non = "train/NonFight/v1.avi"
    val_fight = "train/Fight/v2.avi"
    test_non = "val/NonFight/t1.avi"
    test_fight = "val/Fight/t2.avi"

    _write_synthetic_avi(data_root / val_non, num_frames=6, brightness=20)
    _write_synthetic_avi(data_root / val_fight, num_frames=18, brightness=200)
    _write_synthetic_avi(data_root / test_non, num_frames=16, brightness=30)
    _write_synthetic_avi(data_root / test_fight, num_frames=20, brightness=210)

    pd.DataFrame(
        [
            {"path": val_non, "label": 0, "split": "val"},
            {"path": val_fight, "label": 1, "split": "val"},
            {"path": test_non, "label": 0, "split": "test"},
            {"path": test_fight, "label": 1, "split": "test"},
        ]
    ).to_csv(split_csv, index=False)

    model_id = "fake-org/videomae-violence"
    safe_id = sanitize_model_id(model_id)

    def _fake_card_fetcher(mid: str) -> dict:
        return {
            "model_id": mid,
            "license": "cc-by-nc-4.0",
            "tags": ["video-classification"],
            "base_model": "MCG-NJU/videomae-base",
            "datasets": [],
            "readme_text": "# Fake Model Card\n",
        }

    def _fake_model_loader(_mid: str):
        return _FakeVideoMAE(id2label={0: "NonFight", 1: "Fight"}, num_frames=16), _FakeProcessor()

    # Refuses writing inside read-only data_root.
    with pytest.raises(ReadOnlyDataRootError):
        run_eval_videomae(
            model_id=model_id,
            data_root=data_root,
            split_csv=split_csv,
            splits=["val"],
            out_dir=data_root / "bad_out",
            card_fetcher=_fake_card_fetcher,
            model_loader=_fake_model_loader,
            device_override=("cpu", torch.float32),
        )

    info = run_eval_videomae(
        model_id=model_id,
        data_root=data_root,
        split_csv=split_csv,
        splits=["val", "test"],
        out_dir=out_dir,
        batch_size=2,
        card_fetcher=_fake_card_fetcher,
        model_loader=_fake_model_loader,
        device_override=("cpu", torch.float32),
    )

    card_json = out_dir / f"model_card_{safe_id}.json"
    val_csv = out_dir / f"preds_val_{safe_id}.csv"
    test_csv = out_dir / f"preds_test_{safe_id}.csv"
    run_info_json = out_dir / "videomae_run_info.json"

    assert card_json.is_file()
    assert val_csv.is_file()
    assert test_csv.is_file()
    assert run_info_json.is_file()

    val_df = pd.read_csv(val_csv)
    assert list(val_df.columns) == ["path", "label", "score"]
    assert list(val_df["path"]) == [val_non, val_fight]
    assert val_df["score"].between(0.0, 1.0).all()
    assert float(val_df.loc[1, "score"]) > float(val_df.loc[0, "score"])

    test_df = pd.read_csv(test_csv)
    assert list(test_df["path"]) == [test_non, test_fight]
    assert float(test_df.loc[1, "score"]) > float(test_df.loc[0, "score"])

    saved_info = json.loads(run_info_json.read_text(encoding="utf-8"))
    assert saved_info["model_id"] == model_id
    assert saved_info["clips_per_split"] == {"val": 2, "test": 2}
    assert "Training data: UNKNOWN" in saved_info["warning"]
    assert info["data_source"] == "rwf2000_val+test"


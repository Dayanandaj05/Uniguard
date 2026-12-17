"""Fine-tuning loop on a tiny random model and synthetic clips (no download)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.finetune_videomae import Clips, read_split, train


def test_read_split_skips_test_and_rejects_paths_outside_train(tmp_path: Path) -> None:
    f = tmp_path / "s.csv"
    f.write_text("path,label,group,split\ntrain/a.avi,1,a,train\nval/b.avi,0,b,test\n")
    assert read_split(f) == {"train": [("train/a.avi", 1)], "val": []}
    f.write_text("path,label,group,split\nval/b.avi,0,b,val\n")
    with pytest.raises(ValueError):
        read_split(f)


def test_train_saves_best_model_and_val_scores(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    (tmp_path / "train").mkdir()
    items = []
    for i in range(4):
        rel = f"train/{i}.mp4"
        w = cv2.VideoWriter(str(tmp_path / rel), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
        for _ in range(18):
            w.write(np.full((48, 64, 3), 60 * i, np.uint8))
        w.release()
        items.append((rel, i % 2))
    cfg = transformers.VideoMAEConfig(image_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                      intermediate_size=32, num_labels=2)
    model = transformers.VideoMAEForVideoClassification(cfg)
    data = {s: Clips(tmp_path, items, s == "train", size=32) for s in ("train", "val")}
    history = train(model, data, "cpu", tmp_path, epochs=2, batch=2, lr=1e-4, workers=0)
    assert len(history) == 2 and (tmp_path / "videomae_finetuned.pt").is_file()
    assert len((tmp_path / "val_scores.csv").read_text().splitlines()) == 5

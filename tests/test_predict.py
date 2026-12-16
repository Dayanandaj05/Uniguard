"""Unit tests for `scripts/predict.py` using synthetic arrays and `tmp_path` only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.predict import (
    load_test_features_aligned,
    load_val_features_aligned,
    main as predict_cli_main,
    run_predict,
)
from scripts.train_violence import train_model
from tests.synthetic import make_synthetic_violence_data


def _prepare_synthetic_cache(tmp_path: Path) -> tuple[Path, Path, object]:
    """Create synthetic `train.npz`, `rwf_split.csv`, `test.npz`, and trained cata ckpt."""
    ds = make_synthetic_violence_data(num_groups=16, clips_per_group=4, seed=7)
    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    (cache_dir / "rwf_features").mkdir(parents=True, exist_ok=True)
    (cache_dir / "splits").mkdir(parents=True, exist_ok=True)

    all_feats = np.concatenate([ds.X_train, ds.X_val], axis=0)
    all_motion = np.concatenate([ds.m_train, ds.m_val], axis=0)
    all_labels = np.concatenate([ds.y_train, ds.y_val], axis=0)
    all_paths = ds.paths_train + ds.paths_val

    np.savez(
        cache_dir / "rwf_features" / "train.npz",
        feats=all_feats,
        motion=all_motion,
        labels=all_labels,
        paths=np.array(all_paths),
    )

    split_rows = [
        {"path": p, "label": int(lbl), "split": "train"}
        for p, lbl in zip(ds.paths_train, ds.y_train)
    ] + [
        {"path": p, "label": int(lbl), "split": "val"}
        for p, lbl in zip(ds.paths_val, ds.y_val)
    ]
    pd.DataFrame(split_rows).to_csv(cache_dir / "splits" / "rwf_split.csv", index=False)

    # Also create a synthetic test.npz using distinct paths.
    test_paths = [f"val/syn_test_{i:02d}.avi" for i in range(len(ds.y_val))]
    np.savez(
        cache_dir / "rwf_features" / "test.npz",
        feats=ds.X_val,
        motion=ds.m_val,
        labels=ds.y_val,
        paths=np.array(test_paths),
    )

    train_model(
        ds.X_train,
        ds.m_train,
        ds.y_train,
        ds.X_val,
        ds.m_val,
        ds.y_val,
        output_dir=results_dir,
        variant="cata",
        seed=0,
        epochs=3,
        batch_size=16,
        checkpoint_dir=cache_dir / "checkpoints",
        val_paths=ds.paths_val,
        data_source="synthetic_predict_test",
        device="cpu",
    )
    return cache_dir, results_dir, ds


def test_alignment_failures_raise_loudly(tmp_path: Path) -> None:
    """Path missing, label mismatch, and test.npz length mismatch must all raise ValueError."""
    cache_dir, _, _ = _prepare_synthetic_cache(tmp_path)
    feats_npz = cache_dir / "rwf_features" / "train.npz"
    split_csv = cache_dir / "splits" / "rwf_split.csv"

    # 1. Missing val path in train.npz
    df_bad_path = pd.read_csv(split_csv)
    val_idx = df_bad_path[df_bad_path["split"] == "val"].index[0]
    df_bad_path.loc[val_idx, "path"] = "train/Fight/does_not_exist.avi"
    bad_path_csv = tmp_path / "bad_path.csv"
    df_bad_path.to_csv(bad_path_csv, index=False)
    with pytest.raises(ValueError, match="Path alignment failure"):
        load_val_features_aligned(feats_npz, bad_path_csv)

    # 2. Label mismatch between CSV and NPZ
    df_bad_lbl = pd.read_csv(split_csv)
    val_idx = df_bad_lbl[df_bad_lbl["split"] == "val"].index[0]
    df_bad_lbl.loc[val_idx, "label"] = 1 - int(df_bad_lbl.loc[val_idx, "label"])
    bad_lbl_csv = tmp_path / "bad_lbl.csv"
    df_bad_lbl.to_csv(bad_lbl_csv, index=False)
    with pytest.raises(ValueError, match="Label alignment mismatch"):
        load_val_features_aligned(feats_npz, bad_lbl_csv)

    # 3. Array length mismatch inside test.npz
    bad_test_npz = tmp_path / "bad_test.npz"
    np.savez(
        bad_test_npz,
        feats=np.zeros((3, 16, 1280), dtype=np.float32),
        motion=np.zeros((3, 16), dtype=np.float32),
        labels=np.zeros(3, dtype=np.int64),
        paths=np.array(["a.avi", "b.avi"]),
    )
    with pytest.raises(ValueError, match="Alignment failure"):
        load_test_features_aligned(bad_test_npz)


def test_guard_refuses_test_without_frozen_flag_or_val_json(tmp_path: Path) -> None:
    """Test predictions must be refused unless both frozen flag and val JSON exist."""
    cache_dir, results_dir, _ = _prepare_synthetic_cache(tmp_path)

    # Without --hyperparameters_frozen
    with pytest.raises(PermissionError, match="hyperparameters_frozen"):
        run_predict(
            variant="cata",
            seed=0,
            split="test",
            cache_dir=cache_dir,
            results_dir=results_dir,
            hyperparameters_frozen=False,
            device="cpu",
        )

    # With frozen flag, but missing e1_cata_seed0.json
    (results_dir / "e1_cata_seed0.json").unlink()
    with pytest.raises(FileNotFoundError, match="e1_cata_seed0.json"):
        run_predict(
            variant="cata",
            seed=0,
            split="test",
            cache_dir=cache_dir,
            results_dir=results_dir,
            hyperparameters_frozen=True,
            device="cpu",
        )

    # CLI check without --hyperparameters_frozen against a temp config
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"data_root: {tmp_path / 'data'}\n"
        f"data_root_readonly: true\n"
        f"cache_dir: {cache_dir}\n"
        f"output_dir: {tmp_path / 'out'}\n",
        encoding="utf-8",
    )
    code = predict_cli_main(
        ["--variant", "cata", "--seed", "0", "--split", "test", "--config", str(cfg_path)]
    )
    assert code != 0


def test_predict_val_and_test_outputs_and_log(tmp_path: Path) -> None:
    """Val/test runs produce exact CSV columns, attn NPZ (cata only), and test log."""
    cache_dir, results_dir, ds = _prepare_synthetic_cache(tmp_path)

    val_res = run_predict(
        variant="cata",
        seed=0,
        split="val",
        cache_dir=cache_dir,
        results_dir=results_dir,
        device="cpu",
    )
    val_csv = Path(val_res["preds_csv"])
    val_attn = Path(val_res["attn_npz"])
    assert val_csv.is_file()
    assert val_attn.is_file()

    with val_csv.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(reader)
    assert header == ["path", "label", "score"]
    assert len(rows) == len(ds.y_val)
    assert [r[0] for r in rows] == ds.paths_val

    with np.load(val_attn, allow_pickle=False) as npz:
        assert npz["attention"].shape == (len(ds.y_val), 16)
        assert npz["motion"].shape == (len(ds.y_val), 16)
        assert list(npz["paths"]) == ds.paths_val

    # Test run with frozen flag + validation JSON logs to test_access_log.csv.
    test_res = run_predict(
        variant="cata",
        seed=0,
        split="test",
        cache_dir=cache_dir,
        results_dir=results_dir,
        hyperparameters_frozen=True,
        device="cpu",
    )
    assert Path(test_res["preds_csv"]).is_file()
    assert Path(test_res["attn_npz"]).is_file()

    log_df = pd.read_csv(results_dir / "test_access_log.csv")
    assert list(log_df.columns) == ["timestamp", "variant", "seed"]
    assert len(log_df) == 1
    assert log_df.loc[0, "variant"] == "cata"
    assert int(log_df.loc[0, "seed"]) == 0

    # Mean variant should NOT emit attn NPZ.
    train_model(
        ds.X_train,
        ds.m_train,
        ds.y_train,
        ds.X_val,
        ds.m_val,
        ds.y_val,
        output_dir=results_dir,
        variant="mean",
        seed=1,
        epochs=2,
        batch_size=16,
        checkpoint_dir=cache_dir / "checkpoints",
        val_paths=ds.paths_val,
        data_source="synthetic_predict_test",
        device="cpu",
    )
    mean_res = run_predict(
        variant="mean",
        seed=1,
        split="val",
        cache_dir=cache_dir,
        results_dir=results_dir,
        device="cpu",
    )
    assert mean_res["attn_npz"] is None
    assert not (results_dir / "attn_val_mean_seed1.npz").exists()


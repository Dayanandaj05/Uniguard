"""Evaluate a pretrained VideoMAE violence classifier on RWF-2000 val/test clips.

Intended primarily for Colab GPU (`fp16` on CUDA), and also runs on MPS/CPU.
Requires `transformers` and `huggingface_hub` (listed in `requirements_colab.txt`).

Examples:
    python scripts/eval_videomae.py \
        --model_id <hf-org/videomae-checkpoint> \
        --data_root data \
        --split_csv cache/splits/rwf_split.csv \
        --splits val test \
        --out_dir outputs/results \
        --batch_size 4
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Mapping, Sequence

# Allow `python scripts/eval_videomae.py` without PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
import torch

from src.common.paths import assert_not_inside_data_root, load_paths


def sanitize_model_id(model_id: str) -> str:
    """Convert a Hugging Face model ID into a safe filename token."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.replace("/", "__")).strip("_")


def select_eval_device() -> tuple[str, torch.dtype]:
    """Select best device and precision (`float16` on CUDA, `float32` on MPS/CPU)."""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def resolve_fight_label_id(
    id2label: Mapping[int | str, str],
    override: int | None = None,
) -> int:
    """Determine which label ID corresponds to Fight/violence, or stop loudly.

    Never guesses generic labels such as LABEL_0 / LABEL_1. If no unambiguous
    violence/fight label name is found, raises `ValueError` so the user can
    inspect `id2label` and supply `--fight_label_id`.
    """
    normalized: dict[int, str] = {int(k): str(v) for k, v in id2label.items()}
    if not normalized:
        raise ValueError("model.config.id2label is empty; cannot determine fight label id.")

    if override is not None:
        if int(override) not in normalized:
            raise ValueError(
                f"--fight_label_id {override} not in id2label={normalized}."
            )
        return int(override)

    pos_matches: list[int] = []
    for idx, label_name in normalized.items():
        low = label_name.strip().lower()
        is_negative = any(neg in low for neg in ("non", "no_", "no-", "normal", "safe"))
        is_positive = ("fight" in low) or ("violen" in low)
        if is_positive and not is_negative:
            pos_matches.append(idx)

    if len(pos_matches) == 1:
        return pos_matches[0]

    raise ValueError(
        f"Cannot unambiguously determine which label id means Fight/violence from "
        f"id2label={normalized}. Stopping without guessing. Inspect the model card "
        f"and re-run with `--fight_label_id <ID>`."
    )


def fetch_hf_model_card(model_id: str) -> dict[str, Any]:
    """Fetch model card metadata and full README text via `huggingface_hub`."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to fetch model cards. "
            "Install `requirements_colab.txt` first."
        ) from exc

    api = HfApi()
    info = api.model_info(model_id)
    card_data = info.card_data.to_dict() if getattr(info, "card_data", None) else {}

    readme_text = ""
    try:
        readme_file = hf_hub_download(repo_id=model_id, filename="README.md")
        readme_text = Path(readme_file).read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        readme_text = f"<README.md unavailable: {exc}>"

    tags = list(getattr(info, "tags", []) or [])
    datasets = card_data.get("datasets")
    if datasets is None:
        datasets = [t.split("dataset:", 1)[1] for t in tags if t.startswith("dataset:")]
    elif isinstance(datasets, str):
        datasets = [datasets]

    license_val = card_data.get("license")
    if license_val is None:
        lic_tags = [t.split("license:", 1)[1] for t in tags if t.startswith("license:")]
        license_val = lic_tags[0] if len(lic_tags) == 1 else (lic_tags or None)

    return {
        "model_id": model_id,
        "license": license_val,
        "tags": tags,
        "base_model": card_data.get("base_model"),
        "datasets": datasets or [],
        "readme_text": readme_text,
    }


def load_hf_videomae(model_id: str) -> tuple[Any, Any]:
    """Load pretrained VideoMAE model and VideoMAEImageProcessor from Hugging Face."""
    try:
        from transformers import (
            AutoModelForVideoClassification,
            VideoMAEImageProcessor,
        )
    except ImportError as exc:
        raise ImportError(
            "transformers is required for eval_videomae.py. "
            "Install `requirements_colab.txt` first."
        ) from exc

    processor = VideoMAEImageProcessor.from_pretrained(model_id)
    model = AutoModelForVideoClassification.from_pretrained(model_id)
    return model, processor


def read_uniform_video_frames(video_path: Path, num_frames: int) -> list[np.ndarray]:
    """Decode video with OpenCV and uniformly sample `num_frames` RGB frames.

    Short clips (`len(frames) < num_frames`) are padded by repeating the last frame.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"Failed to decode any frames from video: {video_path}")

    if len(frames) < num_frames:
        padded = list(frames)
        while len(padded) < num_frames:
            padded.append(frames[-1])
        return padded

    indices = np.linspace(0, len(frames) - 1, num=num_frames, dtype=int)
    return [frames[int(i)] for i in indices]


def _resolve_video_on_disk(data_root: Path, rel_path: str) -> Path:
    """Resolve a split CSV relative path under `data_root` (supporting `rwf2000/`)."""
    direct = data_root / rel_path
    if direct.is_file():
        return direct
    nested = data_root / "rwf2000" / rel_path
    if nested.is_file():
        return nested
    return direct


def _load_split_rows(
    split_csv: Path,
    split_name: str,
    data_root: Path,
) -> list[tuple[str, int]]:
    """Load `(path, label)` rows for `split_name` from `split_csv`."""
    if not split_csv.is_file():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")

    df = pd.read_csv(split_csv)
    for col in ("path", "split", "label"):
        if col not in df.columns:
            raise ValueError(
                f"Split CSV '{split_csv}' must contain 'path', 'split', 'label'; "
                f"found {list(df.columns)}."
            )

    sub = df[df["split"] == split_name]
    if sub.empty and split_name == "test":
        # Fallback if rwf_split.csv only holds carved train/val and official val/ is on disk.
        video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        candidates = [data_root / "val", data_root / "rwf2000" / "val"]
        val_dir = next((c for c in candidates if c.is_dir()), None)
        if val_dir is not None:
            discovered: list[tuple[str, int]] = []
            for cls_name, lbl in (("Fight", 1), ("NonFight", 0)):
                cls_dir = val_dir / cls_name
                if cls_dir.is_dir():
                    for p in sorted(cls_dir.rglob("*")):
                        if p.is_file() and p.suffix.lower() in video_exts:
                            discovered.append((p.relative_to(data_root).as_posix(), lbl))
            if discovered:
                return discovered

    if sub.empty:
        raise ValueError(
            f"No rows found for split='{split_name}' in '{split_csv}'."
        )

    return [
        (str(row["path"]), int(row["label"]))
        for _, row in sub.iterrows()
    ]


def run_eval_videomae(
    *,
    model_id: str,
    data_root: Path | str,
    split_csv: Path | str,
    splits: Sequence[str],
    out_dir: Path | str,
    batch_size: int = 4,
    fight_label_id: int | None = None,
    card_fetcher: Callable[[str], dict[str, Any]] | None = None,
    model_loader: Callable[[str], tuple[Any, Any]] | None = None,
    device_override: tuple[str, torch.dtype] | None = None,
) -> dict[str, Any]:
    """Run VideoMAE metadata capture and zero-shot/eval inference across splits."""
    data_root_path = Path(data_root)
    split_csv_path = Path(split_csv)
    out_path = assert_not_inside_data_root(
        Path(out_dir), data_root_path, label="out_dir"
    )
    out_path.mkdir(parents=True, exist_ok=True)

    safe_id = sanitize_model_id(model_id)

    # 1. Fetch and persist model card metadata BEFORE inference.
    fetch_fn = card_fetcher if card_fetcher is not None else fetch_hf_model_card
    card_meta = fetch_fn(model_id)
    card_json_path = out_path / f"model_card_{safe_id}.json"
    card_json_path.write_text(json.dumps(card_meta, indent=2), encoding="utf-8")
    print("Model card metadata:")
    print(json.dumps(card_meta, indent=2))

    # 2. Load model + processor and validate id2label + expected num_frames.
    load_fn = model_loader if model_loader is not None else load_hf_videomae
    model, processor = load_fn(model_id)
    id2label = getattr(model.config, "id2label", {})
    num_frames = int(getattr(model.config, "num_frames", 16))
    print(f"model.config.id2label: {id2label}")
    print(f"Expected num_frames:   {num_frames}")

    fight_idx = resolve_fight_label_id(id2label, override=fight_label_id)

    device, dtype = (
        device_override if device_override is not None else select_eval_device()
    )
    model = model.to(device=device, dtype=dtype)
    model.eval()

    clips_per_split: dict[str, int] = {}
    wall_time_per_clip_s: dict[str, float] = {}
    pred_csv_paths: dict[str, str] = {}

    for split_name in splits:
        if split_name not in ("val", "test"):
            raise ValueError(f"Unsupported split '{split_name}'. Expected 'val' or 'test'.")

        rows = _load_split_rows(split_csv_path, split_name, data_root_path)
        t_split_start = time.perf_counter()
        all_scores: list[float] = []

        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            batch_clips = [
                read_uniform_video_frames(
                    _resolve_video_on_disk(data_root_path, rel_path),
                    num_frames=num_frames,
                )
                for rel_path, _ in batch_rows
            ]
            inputs = processor(batch_clips, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)

            with torch.no_grad():
                outputs = model(pixel_values=pixel_values)
                probs = torch.softmax(outputs.logits.float(), dim=-1)
                fight_probs = probs[:, fight_idx].detach().cpu().numpy().tolist()
            all_scores.extend(float(p) for p in fight_probs)

        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t_split_start

        clips_per_split[split_name] = len(rows)
        wall_time_per_clip_s[split_name] = elapsed / max(len(rows), 1)

        csv_path = out_path / f"preds_{split_name}_{safe_id}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "label", "score"])
            for (rel_path, lbl), sc in zip(rows, all_scores):
                writer.writerow([rel_path, int(lbl), f"{sc:.6f}"])
        pred_csv_paths[split_name] = str(csv_path)

    datasets_list = card_meta.get("datasets") or []
    training_data_str = (
        ", ".join(str(d) for d in datasets_list) if datasets_list else "UNKNOWN"
    )
    warning_text = (
        "If the checkpoint's training data includes RWF-2000 train or val, "
        f"its scores here are optimistic. Training data: {training_data_str}"
    )

    run_info = {
        "data_source": f"rwf2000_{'+'.join(splits)}",
        "model_id": model_id,
        "safe_id": safe_id,
        "device": device,
        "dtype": str(dtype),
        "fight_label_id": fight_idx,
        "num_frames": num_frames,
        "clips_per_split": clips_per_split,
        "wall_time_per_clip_s": wall_time_per_clip_s,
        "pred_csvs": pred_csv_paths,
        "model_card_json": str(card_json_path),
        "warning": warning_text,
    }
    run_info_path = out_path / "videomae_run_info.json"
    run_info_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    return run_info


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `scripts/eval_videomae.py`."""
    parser = argparse.ArgumentParser(
        description="Evaluate a pretrained Hugging Face VideoMAE checkpoint on RWF-2000."
    )
    parser.add_argument(
        "--model_id",
        type=str,
        required=True,
        help="Hugging Face model repository ID (required; no default).",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Dataset root directory (defaults to configs/default.yaml data_root).",
    )
    parser.add_argument(
        "--split_csv",
        type=str,
        default=None,
        help="Path to rwf_split.csv (defaults to cache/splits/rwf_split.csv).",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["val", "test"],
        choices=["val", "test"],
        help="Splits to evaluate.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory (defaults to outputs/results/).",
    )
    parser.add_argument("--batch_size", type=int, default=4, help="Clip batch size.")
    parser.add_argument(
        "--fight_label_id",
        type=int,
        default=None,
        help="Optional explicit Fight/violence class index if id2label is ambiguous.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to default.yaml.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `scripts/eval_videomae.py`."""
    args = build_arg_parser().parse_args(argv)
    paths = load_paths(args.config)
    paths.ensure_writable_dirs()

    data_root = Path(args.data_root) if args.data_root is not None else paths.data_root
    split_csv = (
        Path(args.split_csv)
        if args.split_csv is not None
        else (paths.cache_dir / "splits" / "rwf_split.csv")
    )
    out_dir = Path(args.out_dir) if args.out_dir is not None else paths.results_dir

    try:
        info = run_eval_videomae(
            model_id=args.model_id,
            data_root=data_root,
            split_csv=split_csv,
            splits=args.splits,
            out_dir=out_dir,
            batch_size=args.batch_size,
            fight_label_id=args.fight_label_id,
        )
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"WARNING: {info['warning']}")
    print(f"Saved VideoMAE run info to {out_dir / 'videomae_run_info.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


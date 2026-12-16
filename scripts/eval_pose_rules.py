"""Evaluate pose distress rules on labelled keypoint JSON clips.

Examples:
    python scripts/eval_pose_rules.py \
        --input_dir cache/distress_keypoints/tuning \
        --split tuning \
        --clip_set distress_tuning_v1

    python scripts/eval_pose_rules.py \
        --input_dir cache/distress_keypoints/test \
        --split test \
        --clip_set distress_test_v1 \
        --thresholds_frozen

Protocol guard:
Refuses to run when `--split test` unless `--thresholds_frozen` is passed so
that thresholds in `configs/pose_rules.yaml` are never tuned on held-out test clips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

# Allow `python scripts/eval_pose_rules.py` without PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.common.paths import assert_not_inside_data_root, load_paths
from src.person.pose_rules import evaluate_track_pose, load_pose_rules_config


def _parse_binary_label(raw_label: Any) -> int:
    """Normalize integer or string distress labels to `{0, 1}`."""
    if isinstance(raw_label, bool):
        return int(raw_label)
    if isinstance(raw_label, (int, float)):
        val = int(raw_label)
        if val in (0, 1):
            return val
    if isinstance(raw_label, str):
        norm = raw_label.strip().lower()
        if norm in ("1", "yes", "distress", "positive", "abnormal"):
            return 1
        if norm in ("0", "no", "normal", "negative"):
            return 0
    raise ValueError(f"Unsupported binary clip label: {raw_label!r}")


def evaluate_pose_json_dir(
    *,
    input_dir: Path | str,
    split: str,
    clip_set: str,
    output_dir: Path | str,
    pose_config_path: Path | str | None = None,
    thresholds_frozen: bool = False,
) -> dict[str, Any]:
    """Run pose distress rules over labelled keypoint JSON files and write metrics."""
    if split not in ("tuning", "val", "test"):
        raise ValueError(f"Unsupported split '{split}'. Expected tuning, val, or test.")
    if not clip_set or not clip_set.strip():
        raise ValueError("--clip_set must be a non-empty string.")
    if split == "test" and not thresholds_frozen:
        raise PermissionError(
            "Refusing to evaluate '--split test' without '--thresholds_frozen'. "
            "Tune pose thresholds on the tuning split first, then freeze them."
        )

    in_dir = Path(input_dir)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Keypoint JSON directory not found: {in_dir}")

    json_files = sorted(in_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No keypoint JSON files found in: {in_dir}")

    pose_cfg = load_pose_rules_config(pose_config_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true: list[int] = []
    y_pred: list[int] = []
    unknown_clips = 0
    per_clip: list[dict[str, Any]] = []

    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        label = _parse_binary_label(payload["label"])
        fps = float(payload.get("fps", 30.0))

        if "tracks" in payload:
            tracks = [np.asarray(t, dtype=np.float64) for t in payload["tracks"]]
        elif "keypoints" in payload:
            tracks = [np.asarray(payload["keypoints"], dtype=np.float64)]
        else:
            raise KeyError(
                f"Clip JSON '{jf}' must contain either 'keypoints' or 'tracks'."
            )

        track_results = [evaluate_track_pose(tr, fps=fps, config=pose_cfg) for tr in tracks]
        states = [r.overall_state for r in track_results]

        if any(s == "yes" for s in states):
            clip_state = "yes"
            pred = 1
            clip_score = max(r.overall_score for r in track_results if r.overall_state != "unknown")
        elif any(s == "no" for s in states):
            clip_state = "no"
            pred = 0
            clip_score = max(r.overall_score for r in track_results if r.overall_state == "no")
        else:
            clip_state = "unknown"
            pred = 0
            clip_score = 0.0
            unknown_clips += 1

        y_true.append(label)
        y_pred.append(pred)
        per_clip.append(
            {
                "clip": str(payload.get("path", jf.name)),
                "label": label,
                "pred": pred,
                "state": clip_state,
                "score": float(clip_score),
            }
        )

    yt = np.array(y_true, dtype=np.int64)
    yp = np.array(y_pred, dtype=np.int64)
    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()

    result = {
        "data_source": clip_set,
        "split": split,
        "thresholds_frozen": bool(thresholds_frozen),
        "num_clips": len(json_files),
        "unknown_clips": unknown_clips,
        "pose_config": pose_cfg,
        "metrics": {
            "accuracy": float(accuracy_score(yt, yp)),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "confusion_matrix": cm,
        },
        "per_clip": per_clip,
    }

    out_path = out_dir / f"pose_rules_{split}_{clip_set}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for `scripts/eval_pose_rules.py`."""
    parser = argparse.ArgumentParser(
        description="Evaluate COCO-17 pose distress rules on labelled keypoint JSONs."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory of labelled keypoint JSON clips.",
    )
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        choices=["tuning", "val", "test"],
        help="Dataset split being evaluated.",
    )
    parser.add_argument(
        "--clip_set",
        type=str,
        required=True,
        help="Clip set name written to output JSON 'data_source'.",
    )
    parser.add_argument(
        "--thresholds_frozen",
        action="store_true",
        help="Required confirmation flag when --split test.",
    )
    parser.add_argument(
        "--pose_config",
        type=str,
        default=None,
        help="Path to pose_rules.yaml (defaults to configs/pose_rules.yaml).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (defaults to outputs/results/).",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to default.yaml.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `scripts/eval_pose_rules.py`."""
    args = build_arg_parser().parse_args(argv)
    paths = load_paths(args.config)
    paths.ensure_writable_dirs()

    out_dir = (
        assert_not_inside_data_root(
            Path(args.output_dir), paths.data_root, label="output_dir"
        )
        if args.output_dir is not None
        else paths.results_dir
    )

    try:
        res = evaluate_pose_json_dir(
            input_dir=args.input_dir,
            split=args.split,
            clip_set=args.clip_set,
            output_dir=out_dir,
            pose_config_path=args.pose_config,
            thresholds_frozen=args.thresholds_frozen,
        )
    except (FileNotFoundError, PermissionError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    m = res["metrics"]
    print(
        f"Evaluated {res['num_clips']} clips ({res['data_source']}, split={res['split']}): "
        f"precision={m['precision']:.4f} recall={m['recall']:.4f} "
        f"f1={m['f1']:.4f} unknown={res['unknown_clips']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


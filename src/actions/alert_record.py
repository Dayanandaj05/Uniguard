"""Build and persist structured JSON alert records (CONTEXT.md section 12)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

from src.common.paths import assert_not_inside_data_root


def build_alert_record(
    *,
    category: str,
    level: str,
    track_id: int | str | None,
    expert_scores: Mapping[str, float],
    rule_fired: str,
    clip_path: str | Path | None = None,
    crop_path: str | Path | None = None,
    timestamp: str | None = None,
    attribution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct an alert record dictionary with all required audit fields."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    record: dict[str, Any] = {
        "timestamp": ts,
        "category": str(category),
        "level": str(level),
        "track_id": track_id,
        "expert_scores": {str(k): float(v) for k, v in expert_scores.items()},
        "rule_fired": str(rule_fired),
        "clip_path": str(clip_path) if clip_path is not None else None,
        "crop_path": str(crop_path) if crop_path is not None else None,
    }
    if attribution is not None:
        record["attribution"] = dict(attribution)
    return record


def save_alert_record(
    record: Mapping[str, Any],
    alerts_dir: Path | str,
    *,
    data_root: Path | str | None = None,
    filename: str | None = None,
) -> Path:
    """Write an alert record JSON into `alerts_dir` (never inside `data_root`)."""
    out_dir = Path(alerts_dir)
    if data_root is not None:
        assert_not_inside_data_root(out_dir, Path(data_root), label="alerts_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        safe_ts = str(record["timestamp"]).replace(":", "-").replace("+", "_")
        track_part = str(record.get("track_id", "scene")).replace(",", "_")
        filename = f"alert_{safe_ts}_{record['level']}_{track_part}.json"

    out_path = out_dir / filename
    out_path.write_text(json.dumps(dict(record), indent=2), encoding="utf-8")
    return out_path


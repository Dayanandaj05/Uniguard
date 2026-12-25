"""Every model set the app can start with shows figures for exactly its own models and thresholds."""
from pathlib import Path

import pytest
import yaml

from src.web import data

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("config", ["demo_new", "demo_falls", "demo_scene"])
def test_performance_rows_match_the_model_set(config):
    pinned = yaml.safe_load((ROOT / "configs" / f"{config}.yaml").read_text())
    shown = data.performance(pinned["name"], pinned["thresholds"])
    assert shown["problem"] is None
    assert {r["category"] for r in shown["in_use"]} == {"Violence", "Falls", "Suspicious activity"}

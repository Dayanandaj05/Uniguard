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


def test_unseen_figures_show_only_for_the_thresholds_they_were_measured_at():
    pinned = yaml.safe_load((ROOT / "configs" / "demo_new.yaml").read_text())
    assert len(data.performance("demo-new", pinned["thresholds"])["unseen"]) == 3
    changed = dict(pinned["thresholds"], fall=0.5)
    assert [r["category"] for r in data.performance("demo-new", changed)["unseen"]] == ["Violence", "Suspicious activity"]


def test_system_screen_names_the_models_of_the_set_in_use():
    assert data.module_names("demo-new")["Falls"].startswith("Random forest")
    assert data.module_names("demo-falls")["Falls"].startswith("Temporal network")
    assert data.module_names("demo-scene")["Suspicious activity"].startswith("Scene model")

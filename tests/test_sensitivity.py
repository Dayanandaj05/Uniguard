from types import SimpleNamespace

import pytest

from src.app.pipeline import WindowDecider
from src.fusion.alerts import AlertConfig
from src.live import presets
from src.rules.zones import validate


def test_presets_change_thresholds_and_balanced_restores_them():
    cfg = AlertConfig(t1_potential=0.5, t2_critical=0.999, release_threshold=0.33, persistence_windows=2, cooldown_seconds=30)
    models = SimpleNamespace(thresholds={"violence_potential": 0.5, "violence_critical": 0.999, "fall": 0.65,
                                         "suspicious": 0.965}, suspicious=SimpleNamespace(threshold=0.965),
                             fall_model={"threshold": 0.65}, alert_cfg=cfg)
    decider = WindowDecider(alert_cfg=cfg, fall_model=models.fall_model)
    presets.apply(models, decider, "quiet")
    assert decider.scene.cfg.t1_potential > 0.9 and models.fall_model["threshold"] == 0.8
    assert decider.scene.cfg.t2_critical == 0.999
    presets.apply(models, decider, "balanced")
    assert decider.scene.cfg.t1_potential == 0.5 and models.suspicious.threshold == 0.965
    assert models.fall_model["threshold"] == 0.65 and models.thresholds["fall"] == 0.65


def test_every_preset_is_measured_and_unknown_names_are_refused():
    table = presets.table()
    assert set(table) == {"quiet", "balanced", "sensitive"} and all(p["measured"] for p in table.values())
    with pytest.raises(ValueError):
        validate({"sensitivity": "maximum"})

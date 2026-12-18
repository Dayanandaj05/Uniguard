import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_pipeline import alert_config, apply_preset


class Sus:
    threshold = 0.9


def test_presets_are_ordered_and_apply():
    p = json.loads(Path("configs/alert_presets.json").read_text())
    s, t = p["strict"], p["standard"]
    assert s["violence_potential"] > t["violence_potential"] and s["fall"] > t["fall"] and s["suspicious"] > t["suspicious"]
    sus = Sus()
    cfg, fall = apply_preset("strict", alert_config(), {"threshold": 0.1, "x": 1}, sus)
    assert cfg.t1_potential == s["violence_potential"] and fall["threshold"] == s["fall"] and fall["x"] == 1
    assert sus.threshold == s["suspicious"] and cfg.release_threshold < cfg.t1_potential <= cfg.t2_critical


def test_no_preset_changes_nothing():
    cfg = alert_config()
    assert apply_preset(None, cfg, {"threshold": 0.1}, Sus()) == (cfg, {"threshold": 0.1})

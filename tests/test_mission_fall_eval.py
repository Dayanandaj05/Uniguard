import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mission_fall_eval import judge, threshold_at


def test_threshold_respects_the_budget():
    normals = np.linspace(0, 1, 100)
    assert (normals >= threshold_at(normals, 0.10)).mean() == 0.10


def test_each_dataset_takes_its_threshold_from_the_others():
    def fold(name, normal_score):
        return {(name, f"n{i}"): (0, normal_score) for i in range(10)} | {(name, "f"): (1, 0.6)}

    out = judge({"le2i": fold("le2i", 0.9), "mcfd": fold("mcfd", 0.1)})["per_dataset"]
    assert out["le2i"]["caught"] == 1.0 and out["le2i"]["false_alarms"] == 1.0  # threshold came from MCFD's low normals
    assert out["mcfd"]["caught"] == 0.0

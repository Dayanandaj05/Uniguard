"""Write the thresholds chosen by tune_alarms.py into the files the live pipeline reads.

The posture hold times are constants in src/experts/distress.py. Previous values stay in git history.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import torch


def main() -> None:
    chosen = json.loads(Path("outputs/results/alarm_tuning.json").read_text())

    fall = joblib.load("cache/fall/fall_classifier.joblib")
    joblib.dump(fall | {"threshold": chosen["fall"]["threshold"]}, "cache/fall/fall_classifier.joblib")

    path = Path("configs/cata_thresholds.json")
    cata = json.loads(path.read_text())
    cata.pop("val_f1_at_t1", None)  # described the old threshold
    cata["t1_potential"] = chosen["violence"]["t1_potential"]
    cata["t1_chosen_on"] = "at most 5% of normal distress tuning clips (scripts/tune_alarms.py)"
    path.write_text(json.dumps(cata, indent=2))

    person = torch.load("weights/person_crime.pt", map_location="cpu", weights_only=True)
    torch.save(person | {"threshold": chosen["suspicious"]["threshold"]}, "weights/person_crime.pt")


if __name__ == "__main__":
    main()

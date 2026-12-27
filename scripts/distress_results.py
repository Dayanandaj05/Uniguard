"""The locked results of the distress signs as rows for the Performance screen.

    python scripts/distress_results.py           # reads outputs/distress/final.json -> configs/unseen_results_distress.json
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(r: dict) -> list[dict]:
    """One row per comparison; shares come from the results file."""
    def row(category: str, about: str, caught: dict, false: dict) -> dict:
        return {"category": category, "set": f"{about}: {caught['clips']} with the sign, {false['clips']} without",
                "clips": caught["clips"] + false["clips"], "recall": caught["share"], "false_alarm_rate": false["share"]}

    return [row("Calling for help", "people raising and lowering both arms, plain background, against clapping and running (KTH, new people)",
                r["help"]["kth_waving_caught"], r["help"]["kth_other_false"]),
            row("Calling for help", "short greeting waves, which the rule is meant to ignore, against 17 other actions (MCAD, new people and cameras)",
                r["help"]["mcad_short_waves_caught"], r["help"]["mcad_other_false"]),
            row("Person down, not moving", "motionless people, videos of 12 s or longer, against sitting and standing ones (HuMoLs)",
                r["down"]["humols_lying_12s_or_longer_caught"], r["down"]["humols_sitting_standing_false"])]


def main() -> None:
    final = json.loads((ROOT / "outputs/distress/final.json").read_text())
    (ROOT / "configs/unseen_results_distress.json").write_text(json.dumps(
        {"data_source": "outputs/distress/final.json, by scripts/distress_results.py", "rows": rows(final["results"])}, indent=1))


if __name__ == "__main__":
    main()

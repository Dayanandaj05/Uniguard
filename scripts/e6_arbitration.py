"""E6: replay cached signals through the real alert code with and without cross-category arbitration.

Sets: distress tuning clips (76 falls, 85 normal) and MEVA normal footage (cache/alarms/{tuning,meva}), and our RWF
validation clips (cache/alarms/rwfval, built by `alarm_signals.py rwfval`) when present. Never the test set.
Writes outputs/experiments/<date>_e6_arbitration/summary.json. Changes no live setting.

Adoption rule (docs/IMPROVE_PLAN.md, fixed before results): a variant is adopted at the standard preset only if
  1. clips with a Distress alert on the fall clips are unchanged,
  2. Violence + Suspicious alerts on the fall clips fall by >= 30%,
  3. RWF validation fight clips with a Violence alert fall by at most 2 clips (needs the rwfval cache), and
  4. alerts on normal clips never increase.
No rwfval cache means the cost is unmeasured and nothing is adopted. Ties go to the variant with fewer rules.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_alarms import Cached
from run_pipeline import alert_config
from src.app.pipeline import analyse
from src.fusion.arbitration import ArbitrationConfig

VARIANTS = {"none": None, "F": ArbitrationConfig(fall_precedence=True), "G": ArbitrationConfig(two_person_gate=True),
            "FG": ArbitrationConfig(fall_precedence=True, two_person_gate=True)}
WRONG = ("Violence", "Suspicious activity")


def replay(which: str, preset: dict, arbitration: ArbitrationConfig | None, fall_clf: dict, cfg) -> list[dict]:
    """Per clip: its label and the modules of the alerts raised."""
    rows = []
    for f in sorted(Path("cache/alarms", which).glob("*.json")):
        c = json.loads(f.read_text())
        r = analyse(c, violence=lambda i, c=c: (c["cata"][i], None), alert_cfg=cfg, fall_model=fall_clf,
                    suspicious=Cached(c["people"], preset["suspicious"], c["fps"], c["num_frames"]),
                    arbitration=arbitration)
        rows.append({"label": c["label"], "modules": [a["module"] for a in r["alerts"]],
                     "hours": c["num_frames"] / c["fps"] / 3600})
    return rows


def summarise(rows: list[dict]) -> dict:
    """Counts the rule needs, for one set of clips."""
    out = {"clips": len(rows), "hours": sum(r["hours"] for r in rows),
           "alerts": sum(len(r["modules"]) for r in rows)}
    for m in ("Distress", "Violence", "Suspicious activity"):
        out[f"clips_with_{m}"] = sum(m in r["modules"] for r in rows)
        out[f"alerts_{m}"] = sum(r["modules"].count(m) for r in rows)
    out["wrong_category_alerts"] = sum(r["modules"].count(m) for r in rows for m in WRONG)
    return out


def main() -> None:
    day = time.strftime("%Y-%m-%d")
    out = Path(f"outputs/experiments/{day}_e6_arbitration")
    out.mkdir(parents=True, exist_ok=True)
    presets = json.loads(Path("configs/alert_presets.json").read_text())
    base_fall = joblib.load("cache/fall/fall_classifier.joblib")
    sets = [w for w in ("tuning", "meva", "rwfval") if any(Path("cache/alarms", w).glob("*.json"))]
    report: dict = {"data_source": "cached signals: distress tuning clips (rule designed after viewing their baseline "
                                   "alerts), MEVA normal footage, RWF-2000 validation clips if present; no test data",
                    "sets_present": sets, "presets": {}}
    for name in ("standard", "strict"):
        p = presets[name]
        fall = dict(base_fall, threshold=p["fall"])
        cfg = replace(alert_config(), t1_potential=p["violence_potential"], release_threshold=p["violence_potential"] * 2 / 3)
        report["presets"][name] = {}
        for variant, arb in VARIANTS.items():
            res: dict = {}
            for which in sets:
                rows = replay(which, p, arb, fall, cfg)
                kinds = {"tuning": (("normal", 0), ("fall", 1)), "meva": (("normal", 0),),
                         "rwfval": (("nonfight", 0), ("fight", 1))}[which]
                for kind, label in kinds:
                    res[f"{which}_{kind}"] = summarise([r for r in rows if r["label"] == label])
            report["presets"][name][variant] = res
    std = report["presets"]["standard"]
    base = std["none"]
    verdicts = {}
    for v in ("F", "G", "FG"):
        r, b = std[v], base
        fall_kept = r["tuning_fall"]["clips_with_Distress"] == b["tuning_fall"]["clips_with_Distress"]
        wrong_cut = 1 - r["tuning_fall"]["wrong_category_alerts"] / max(1, b["tuning_fall"]["wrong_category_alerts"])
        normals = [k for k in r if k.endswith(("normal", "nonfight"))]
        no_increase = all(r[k]["alerts"] <= b[k]["alerts"] for k in normals)
        cost = None if "rwfval_fight" not in r else \
            b["rwfval_fight"]["clips_with_Violence"] - r["rwfval_fight"]["clips_with_Violence"]
        verdicts[v] = {"fall_alerts_kept": fall_kept, "wrong_category_reduction": round(wrong_cut, 3),
                       "normal_alerts_not_increased": no_increase, "rwf_fight_clips_lost": cost,
                       "adopt": bool(fall_kept and wrong_cut >= 0.30 and no_increase and cost is not None and cost <= 2)}
    report["verdicts_standard"] = verdicts
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    for name in ("standard", "strict"):
        print(name)
        for v, res in report["presets"][name].items():
            tf = res["tuning_fall"]
            line = f"  {v:4} fall clips w/ Distress {tf['clips_with_Distress']}/{tf['clips']}  wrong-category alerts {tf['wrong_category_alerts']}"
            if "rwfval_fight" in res:
                line += f"  RWF fight clips w/ Violence {res['rwfval_fight']['clips_with_Violence']}/{res['rwfval_fight']['clips']}"
            print(line)
    print(json.dumps(verdicts, indent=1))


if __name__ == "__main__":
    main()

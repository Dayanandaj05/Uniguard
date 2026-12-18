"""Evaluate each distress posture cue on its own, on held-out clips, with the live hold times (nothing is tuned).

Held-out clips: GMDCSA24 subjects 1 and 4 (falls and normal), UTD-MHAD subjects 6-8, KTH subjects 17-25.
What each cue can be checked against, honestly:
- lying down: positives are the held-out FALL clips (a fall ends lying; a proxy, not a lying-down label).
- crouching: positives are UTD squats. The live system has crouching OFF; it is also shown at a 1 s hold.
- hands covering face, raising hands: no clip in any available set contains the posture, so only the false-alarm
  side (how often it fires on ordinary activity) can be measured. Recall is reported as not evaluable.
Writes outputs/results/posture_cues.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_alarms import CUES, posture_cues
from src.experts.distress import HOLD_SECONDS
from src.person.pose_rules import load_pose_rules_config

ROOT = Path("cache/distress_keypoints/heldout")


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% interval for a proportion k/n."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 4), round((c + h) / d, 4)]


def load() -> list[dict]:
    clips = []
    for f in sorted(ROOT.glob("*/*.json")):
        c = json.loads(f.read_text())
        c["group"] = (f"fall_{c['label']}" if f.parent.name == "falls" else f"{c['source']}_{c['action']}")
        clips.append(c)
    return clips


def main() -> None:
    cfg = load_pose_rules_config()
    clips = load()
    positives = {"lying down": {"fall_1"}, "crouching": {"utd_squat"}, "hands covering face": set(), "raising hands": set()}
    report: dict = {"data_source": "held-out GMDCSA24 subjects 1,4; UTD-MHAD 6-8; KTH 17-25 (pose keypoints, frozen thresholds)",
                    "n_clips": len(clips), "live_holds": {k: v for k, v in HOLD_SECONDS.items()}, "cues": {}}
    for cue in CUES:
        live = HOLD_SECONDS[cue]
        holds = [live] if live is not None else [1.0]
        entry = {"live_hold_seconds": live, "evaluated_at_hold_seconds": holds[0],
                 "positive_groups": sorted(positives[cue]), "note": "live system: off" if live is None else None}
        hit = [cue in posture_cues(c, cfg, holds[0]) for c in clips]
        pos = [c["group"] in positives[cue] for c in clips]
        tp = sum(h and p for h, p in zip(hit, pos)); fp = sum(h and not p for h, p in zip(hit, pos))
        n_pos, n_neg = sum(pos), len(pos) - sum(pos)
        entry |= {"positive_clips": n_pos, "negative_clips": n_neg, "false_alarm_clips": fp,
                  "false_alarm_rate": fp / n_neg, "false_alarm_rate_ci95": wilson(fp, n_neg)}
        if n_pos:
            p, r = tp / max(tp + fp, 1), tp / n_pos
            entry |= {"true_positive_clips": tp, "precision": p, "recall": r, "recall_ci95": wilson(tp, n_pos),
                      "f1": 2 * p * r / max(p + r, 1e-9)}
        else:
            entry["recall"] = "not evaluable: no clip with this posture in any available dataset"
        by_group: dict[str, list[int]] = {}
        for c, h in zip(clips, hit):
            by_group.setdefault(c["group"], []).append(int(h))
        entry["fire_rate_by_group"] = {g: round(sum(v) / len(v), 3) for g, v in sorted(by_group.items())}
        report["cues"][cue] = entry
    Path("outputs/results/posture_cues.json").write_text(json.dumps(report, indent=2))
    for cue, e in report["cues"].items():
        print(f"{cue:22s} hold {e['evaluated_at_hold_seconds']}s  pos {e['positive_clips']:>3} neg {e['negative_clips']:>3}  "
              f"false alarms {e['false_alarm_clips']}/{e['negative_clips']} ({e['false_alarm_rate']:.1%})  "
              f"{'P %.2f R %.2f F1 %.2f' % (e['precision'], e['recall'], e['f1']) if 'precision' in e else e['recall']}")
    print(json.dumps({c: e["fire_rate_by_group"] for c, e in report["cues"].items()}, indent=1))


if __name__ == "__main__":
    main()

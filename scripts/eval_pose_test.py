"""ONE run of the frozen pose rules on held-out subjects. Refuses to overwrite a previous result."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_fall_rule import for_rule, score
import numpy as np
from src.person.pose_rules import load_pose_rules_config


def load(folder: Path) -> list[dict]:
    clips = []
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text())
        d["tracks"] = [np.asarray(t, dtype=np.float64) for t in d["tracks"]]
        clips.append(d)
    return clips


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keypoints", required=True, help="folder with falls/ and actions/")
    ap.add_argument("--out", default="outputs/results/pose_rules_heldout.json")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: the held-out evaluation is run once.")
    cfg = load_pose_rules_config()
    falls, actions = load(Path(a.keypoints) / "falls"), load(Path(a.keypoints) / "actions")
    result = {"data_source": "held-out subjects: GMDCSA24 1 and 4; KTH 17-25; UTD-MHAD 6-8",
              "thresholds_frozen": True, "pose_config": cfg,
              "fall": {"clips": len(falls), **score(falls, cfg, "fall")}}
    for rule in ("crouch", "aggressive_motion"):
        clips = for_rule(actions, rule)
        result[rule] = {src: {"clips": len(sub), "positives": sum(c["label"] for c in sub), **score(sub, cfg, rule)}
                        for src in ("utd", "kth")
                        for sub in [[c for c in clips if c["source"] == src]]
                        if any(c["label"] for c in sub)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

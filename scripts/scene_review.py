"""Score one recording with the UCF-Crime scene model and write scene.json.

    python scripts/scene_review.py VIDEO --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.paths import redact_paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from src.experts.scene_ucf import SceneModel

    try:
        result = SceneModel().review(a.video, lambda p: print(f"PROGRESS {p:.2f}", flush=True))
    except (OSError, ValueError) as exc:  # missing model files or an unreadable video
        sys.exit(redact_paths(f"error: the scene model could not score this video ({exc})"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.json").write_text(json.dumps({"data_source": Path(a.video).name, **result}, indent=1))
    print("STAGE done scene", flush=True)


if __name__ == "__main__":
    main()

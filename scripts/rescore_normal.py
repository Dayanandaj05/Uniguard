"""Replace the VideoMAE scores in the normal-footage tracks with the fine-tuned model's (no re-tracking)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from false_alarms import window_frames
from src.features.videomae import finetuned_scorer
from src.features.windows import sample_indices, window_bounds


def main() -> None:
    import torch

    score = finetuned_scorer("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path("cache/normal/tracks_ft")
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path("cache/normal/tracks").glob("*.json")):
        d = json.loads(f.read_text())
        video = Path("cache/normal/meva") / d["path"]
        if not video.is_file():
            video = video.with_name(f.stem.rsplit(".", 1)[-1] + ".avi")
        bounds = window_bounds(d["num_frames"], d["fps"])
        d["pretrained"] = [score(window_frames(video, [s + int(j) for j in sample_indices(e - s)]))
                           for s, e in bounds]
        (out / f.name).write_text(json.dumps(d))
        print(f.stem, len(bounds), round(max(d["pretrained"]), 3), flush=True)


if __name__ == "__main__":
    main()

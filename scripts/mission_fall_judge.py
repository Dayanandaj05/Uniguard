"""Score the final video fall models on the development sets, in 5 s windows (mission S4-V; for a Kaggle CPU kernel).

    python scripts/mission_fall_judge.py --out DIR

CAUCAFall (all) and GMDCSA24 subjects 1 and 4 are development data: never trained on. Writes windows.csv with the
full-frame and person-crop probability of every window; the rule is applied by scripts/mission_fall_verdict.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mission_fall_train import MEAN, STD  # noqa: E402
from mission_fall_windows import GMDCSA, count, crop_box, curl, jpegs, read  # noqa: E402

from src.features.windows import sample_indices, window_bounds  # noqa: E402

CAUCA = "https://data.mendeley.com/public-api/zip/7w7fccy7ky/download/4"


def videos(work: Path):
    """(dataset, name, path) of every development video, one at a time."""
    archive = work / "cauca.zip"
    curl(CAUCA, archive)
    with zipfile.ZipFile(archive) as z:
        for member in sorted(m for m in z.namelist() if m.lower().endswith((".avi", ".mp4"))):
            path = work / ("v" + Path(member).suffix.lower())
            path.write_bytes(z.read(member))
            yield "cauca", member, path
    archive.unlink()
    with urllib.request.urlopen(GMDCSA, timeout=120) as reply:
        files = json.load(reply)["files"]
    archive = work / "gmdcsa.zip"
    curl(next(f["links"]["self"] for f in files if f["key"].endswith(".zip")), archive)
    with zipfile.ZipFile(archive) as z:
        for member in sorted(z.namelist()):
            m = re.search(r"Subject[ _]([14])/(ADL|Fall)/(\d+)\.mp4$", member)
            if m:
                path = work / "g.mp4"
                path.write_bytes(z.read(member))
                yield "gmdcsa", f"Subject_{m[1]}/{m[2]}/{m[3]}", path


def tensor(blobs: list[np.ndarray]) -> np.ndarray:
    """The same pixels the training saw: the stored JPEG, resized to 224 and normalised."""
    frames = [cv2.resize(cv2.imdecode(b, 1), (224, 224)) for b in blobs]
    x = np.stack(frames)[..., ::-1].astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    import torch
    from transformers import VideoMAEForVideoClassification
    from ultralytics import YOLO

    work = Path("/kaggle/temp/work")
    work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    found = next((p for p in Path("/kaggle/input").rglob("final_full/config.json")), None)
    if found is None:  # the training kernel's output is zipped
        with zipfile.ZipFile(next(Path("/kaggle/input").rglob("out.zip"))) as z:
            z.extractall(work / "models", [m for m in z.namelist() if m.startswith(("final_full/", "final_crop/"))])
        found = work / "models" / "final_full" / "config.json"
    models = {v: VideoMAEForVideoClassification.from_pretrained(found.parents[1] / f"final_{v}").float().eval()
              for v in ("full", "crop")}
    detector = YOLO("yolov8n.pt")
    with (a.out / "windows.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "video", "start", "full", "crop"])
        done = 0
        for dataset, name, path in videos(work):
            frames_n, fps = count(path)
            for start, end in window_bounds(frames_n, fps):
                picks = [start + int(i) for i in sample_indices(end - start)]
                frames = read(path, set(picks))
                clip = [frames[p] for p in picks if p in frames]
                if len(clip) < 16:
                    continue
                box = crop_box(clip, detector)
                view = clip if box is None else [f[box[1]:box[3], box[0]:box[2]] for f in clip]
                p = []
                for key, pictures in (("full", clip), ("crop", view)):
                    with torch.no_grad():
                        logits = models[key](pixel_values=torch.from_numpy(tensor(jpegs(pictures)))[None]).logits
                    p.append(float(logits.softmax(-1)[0, 1]))
                writer.writerow([dataset, name, f"{start / fps:.2f}", f"{p[0]:.6f}", f"{p[1]:.6f}"])
                fh.flush()
            done += 1
            if done % 10 == 0:
                print(done, "videos", flush=True)


if __name__ == "__main__":
    main()

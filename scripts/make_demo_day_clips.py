"""Build the six clips of the staff demo (demo/day/, not in git) from cached public datasets.

    python scripts/make_demo_day_clips.py

Short clips of the same place are joined, never altered inside. No live model was trained on any of them. The list of
sources goes to demo/day/sources.json; titles, credits and camera settings are in demo/demo_day.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo/day"
SCFD = ROOT / "cache/locked/scfd/fight-detection-surv-dataset-master"
HOME = ROOT / "cache/distress/clips/test"
KTH = ROOT / "cache/distress_sprint/raw/locked/kth"
# name: (width, height, fps, [(file, start s, length s or None)])
CLIPS: dict[str, tuple[int, int, int, list[tuple[Path, float, float | None]]]] = {
    "1_normal": (1280, 720, 30, [(ROOT / "cache/locked/meva_normal/2018-03-07.17-35-00.17-40-00.school.G638.r13.mp4", 100, 75)]),
    "2_violence": (1280, 720, 30, [(SCFD / f, 0, None) for f in (
        "noFight/nofi039.mp4", *(f"fight/fi{k:03d}.mp4" for k in range(51, 56)), "noFight/nofi041.mp4", "noFight/nofi040.mp4",
        "noFight/nofi042.mp4")]),
    "3_fall": (1280, 720, 30, [(HOME / f"gmdcsa24_s1_{n}.mp4", 0, None) for n in (
        "normal_08", "normal_09", "normal_10", "fall_05", "normal_11", "normal_12", "normal_07")]),
    "4_help": (640, 480, 25, [(KTH / "person09_handwaving_d1_uncomp.avi", 0, None)]),
    "5_zone": (768, 576, 25, [(ROOT / "cache/mission/caviar/lisbon/TwoEnterShop1front.mpg", 0, 60)]),
    "6_missed_fall": (1280, 720, 30, [(HOME / f"gmdcsa24_s1_{n}.mp4", 0, None) for n in (
        "normal_13", "normal_14", "fall_14", "normal_15", "normal_16")]),
}


def build(name: str) -> dict:
    """Join the parts of one clip at one size and frame rate, without sound."""
    width, height, fps, parts = CLIPS[name]
    command = ["ffmpeg", "-v", "error", "-y"]
    for path, start, length in parts:
        command += ["-ss", str(start), *(["-t", str(length)] if length else []), "-i", str(path)]
    chain = "".join(f"[{i}:v]fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{i}];" for i in range(len(parts)))
    chain += "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[out]"
    target = OUT / f"{name}.mp4"
    subprocess.run([*command, "-filter_complex", chain, "-map", "[out]", "-an", "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)], check=True)
    seconds = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                             "csv=p=0", str(target)]))
    return {"seconds": round(seconds, 1), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "sources": [str(p.relative_to(ROOT)) + (f" from {s} s, {n} s" if n else "") for p, s, n in parts]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    made = {name: build(name) for name in CLIPS}
    (OUT / "sources.json").write_text(json.dumps(made, indent=1))
    for name, info in made.items():
        print(name, info["seconds"], "s", len(info["sources"]), "parts")


if __name__ == "__main__":
    main()

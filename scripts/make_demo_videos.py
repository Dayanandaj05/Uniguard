"""Build the demo's videos from cached public datasets: the five test clips and the folder of videos to upload.

    python scripts/make_demo_videos.py [NAME ...]    demo/tests/ and demo_videos/, neither in git; e.g. fall_1 rebuilds one

Short clips of the same place are joined, never altered inside. No live model was trained on any of them. They were picked
by looking at what the system does with them, so they say nothing about accuracy.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCFD = "cache/locked/scfd/fight-detection-surv-dataset-master"
HOME, KTH = "cache/distress/clips/test", "cache/distress_sprint/raw/locked/kth"
SHOP, MEVA = "cache/mission/caviar/lisbon", "cache/locked/meva_normal"
DOOR = {"movers": True, "zones": [{"name": "zone", "polygon": [[0.55, 0.38], [0.86, 0.38], [0.86, 0.53], [0.55, 0.53]], "entry": True}]}
Part = tuple[str, float, float | None]


def fights(*numbers: int) -> list[Part]:
    return [(f"{SCFD}/fight/fi{n:03d}.mp4", 0, None) for n in numbers]


def home(*names: str) -> list[Part]:
    return [(f"{HOME}/gmdcsa24_{n}.mp4", 0, None) for n in names]


# file: (width, height, frames a second, parts (file, start, seconds or None = all))
CLIPS: dict[str, tuple[int, int, int, list[Part]]] = {
    "demo/tests/normal.mp4": (1280, 720, 30, [(f"{MEVA}/2018-03-07.17-35-00.17-40-00.school.G638.r13.mp4", 100, 40)]),
    "demo/tests/violence.mp4": (1280, 720, 30, [(f"{SCFD}/noFight/nofi007.mp4", 0, None), *fights(85, 86, 87, 88)]),
    "demo/tests/fall.mp4": (1280, 720, 30, home("s1_normal_10", "s1_fall_05", "s1_normal_11")),
    "demo/tests/help.mp4": (640, 480, 25, [(f"{KTH}/person24_handwaving_d3_uncomp.avi", 0, None)]),
    "demo/tests/zone.mp4": (768, 576, 25, [(f"{SHOP}/TwoEnterShop1front.mpg", 14, 26)]),
    "demo_videos/violence_1.mp4": (1280, 720, 30, fights(78, 79, 80, 81)),
    "demo_videos/violence_2.mp4": (1280, 720, 30, fights(46, 47, 49, 50)),
    "demo_videos/violence_3.mp4": (1280, 720, 30, fights(93, 94, 95)),
    "demo_videos/fall_1.mp4": (1280, 720, 30, home("s1_normal_13", "s1_fall_12", "s1_normal_15")),
    "demo_videos/fall_2.mp4": (1280, 720, 30, home("s4_normal_03", "s4_fall_04", "s4_normal_05")),
    "demo_videos/fall_3.mp4": (1280, 720, 30, home("s1_normal_08", "s1_fall_03", "s1_normal_07")),
    "demo_videos/help_1.mp4": (640, 480, 25, [(f"{KTH}/person16_handwaving_d1_uncomp.avi", 0, None)]),
    "demo_videos/help_2.mp4": (640, 480, 25, [(f"{KTH}/person20_handwaving_d3_uncomp.avi", 0, None)]),
    "demo_videos/down_1.mp4": (1280, 720, 30, [("cache/distress_sprint/raw/humols_short/1.mp4", 0, None)]),
    "demo_videos/down_2.mp4": (640, 480, 25, [("cache/distress_sprint/raw/humols_short/32.mp4", 0, None)]),
    "demo_videos/zone_1.mp4": (768, 576, 25, [(f"{SHOP}/TwoEnterShop3front.mpg", 4, 28)]),
    "demo_videos/zone_2.mp4": (768, 576, 25, [(f"{SHOP}/OneStopEnter1front.mpg", 7, 25)]),
    "demo_videos/normal_1.mp4": (1280, 720, 30, [(f"{MEVA}/2018-03-07.17-35-00.17-40-00.school.G638.r13.mp4", 200, 40)]),
    "demo_videos/normal_2.mp4": (1280, 720, 30, home("s1_normal_09", "s1_normal_10", "s1_normal_11", "s1_normal_12")),
}


def build(target: str) -> dict:
    """Join the parts of one clip at one size and frame rate, without sound."""
    width, height, fps, parts = CLIPS[target]
    command = ["ffmpeg", "-v", "error", "-y"]
    for path, start, length in parts:
        command += ["-ss", str(start), *(["-t", str(length)] if length else []), "-i", str(ROOT / path)]
    chain = "".join(f"[{i}:v]fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{i}];" for i in range(len(parts)))
    chain += "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[out]"
    out = ROOT / target
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([*command, "-filter_complex", chain, "-map", "[out]", "-an", "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    seconds = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)]))
    return {"seconds": round(seconds, 1), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "sources": [p + (f" from {s} s, {n} s" if n else "") for p, s, n in parts]}


def main() -> None:
    names = sys.argv[1:]
    targets = [t for t in CLIPS if not names or Path(t).stem in names]
    listing = ROOT / "demo/tests/sources.json"
    made = json.loads(listing.read_text()) if names and listing.is_file() else {}
    with ThreadPoolExecutor(3) as pool:
        made.update(zip(targets, pool.map(build, targets)))
    listing.write_text(json.dumps(made, indent=1))
    zones = ROOT / "cache/demo_zones.json"  # the marked shop door of the two zone videos, as if drawn on the screen
    kept = json.loads(zones.read_text()) if zones.is_file() else {}
    kept.update({made[f"demo_videos/{n}.mp4"]["sha256"]: DOOR for n in ("zone_1", "zone_2")})
    zones.write_text(json.dumps(kept, indent=1))
    for target, info in made.items():
        print(f"{target:<30} {info['seconds']:>5} s")


if __name__ == "__main__":
    main()

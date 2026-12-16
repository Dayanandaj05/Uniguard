"""Turn the downloaded public fall datasets into tuning/test clips plus a manifest.

Split is by person AND room: GMDCSA24 subjects 1 and 4 are held-out test; subjects 2 and 3 (same room)
and all of UR Fall (performers not identified) are tuning. Labels come from the datasets' own
fall / daily-activity folders: distress=1 means a staged fall.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

import cv2

TEST_SUBJECTS = {1, 4}
LICENSES = {"urfd": "CC BY-NC-SA 4.0 (non-commercial academic)", "gmdcsa24": "MIT (GitHub); CC BY 4.0 (Zenodo)"}
FIELDS = ["clip", "split", "label", "category", "source", "subject", "license", "original"]


def plan_clips(raw: Path) -> list[dict[str, str | int]]:
    """One manifest row per raw clip, with its split and label. Reads file names only."""
    rows: list[dict[str, str | int]] = []

    def add(src: str, subject: str, split: str, fall: bool, num: str, path: Path) -> None:
        cat = "fall" if fall else "normal"
        name = f"{src}_{'' if subject == 'unknown' else f's{subject}_'}{cat}_{num}.mp4"
        rows.append(dict(clip=f"{split}/{name}", split=split, label=int(fall), category=cat, source=src,
                         subject=subject, license=LICENSES[src], original=path.relative_to(raw).as_posix()))

    for p in sorted(raw.glob("urfd/*.mp4")):
        m = re.fullmatch(r"(fall|adl)-(\d+)-cam0", p.stem)
        if m:
            add("urfd", "unknown", "tuning", m[1] == "fall", m[2], p)
    for p in sorted(raw.glob("gmdcsa24/x/*/Subject */*/*.mp4")):
        subject = int(p.parts[-3].split()[-1])
        add("gmdcsa24", str(subject), "test" if subject in TEST_SUBJECTS else "tuning",
            p.parts[-2] == "Fall", p.stem, p)
    return rows


def crop_right_half(src: Path, dst: Path) -> None:
    """UR Fall videos are depth (left) beside RGB (right): keep the RGB half."""
    cap = cv2.VideoCapture(str(src))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w - w // 2, h))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame[:, w // 2:])
        n += 1
    cap.release()
    out.release()
    if n == 0:
        raise ValueError(f"no frames decoded: {src}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="cache/distress/raw")
    ap.add_argument("--out", default="cache/distress/clips")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    rows = plan_clips(raw)
    for r in rows:
        src, dst = raw / str(r["original"]), out / str(r["clip"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            continue
        if r["source"] == "urfd":
            crop_right_half(src, dst)
        else:
            os.link(src, dst)  # hard link: no extra disk space
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for split in ("tuning", "test"):
        labels = [r["label"] for r in rows if r["split"] == split]
        print(f"{split}: {len(labels)} clips, {sum(labels)} falls, {len(labels) - sum(labels)} normal")


if __name__ == "__main__":
    main()

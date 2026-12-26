"""Zip everything that is deliberately NOT on public GitHub, for copying to another machine.

Run it yourself: `python scripts/pack_private.py`. Unzip the result into the cloned repo root.
Keep the zip private (USB stick or a private drive): it holds RWF-2000 data and test-set files.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ITEMS = ["CONTEXT.md", "cache/uniguard_out", "outputs", "weights", "sample_clips.zip",
         "cache/distress/clips", "cache/hf", "cache/demo_models", "cache/fall", "cache/overnight/ucf_mil", "demo/clips", "demo/mode"]  # cache/hf: CLIP weights for the optional ensemble


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="../uniguard_private.zip")
    out = Path(ap.parse_args().out)
    repo = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for item in ITEMS:
            p = repo / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            if not files:
                print("missing or empty:", item)
            for f in files:
                z.write(f, f.relative_to(repo).as_posix())
    print(f"wrote {out.resolve()} ({out.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()

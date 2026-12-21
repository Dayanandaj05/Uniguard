"""Label who takes part in each fight: ground truth for violence-person attribution (run after attribution_labels.py prepare).

    streamlit run src/app/label_attribution.py

Each clip shows every tracked person boxed with an ID (half speed). Tick every ID that belongs to someone taking part in the
fight (hitting, pushing, grappling, or being attacked). The same person may have several IDs over the clip: tick all of them.
Labels are written to labels/attribution_rwfval.csv after each save.
"""
from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CLIPS = ROOT / "cache" / "attribution"
LABELS = ROOT / "labels" / "attribution_rwfval.csv"
FIELDS = ["key", "clip", "involved_ids", "fighter_not_boxed", "unclear", "note", "time"]


def read_manifest() -> list[dict]:
    with open(CLIPS / "manifest.csv", newline="") as fh:
        return list(csv.DictReader(fh))


def read_labels() -> dict[str, dict]:
    if not LABELS.is_file():
        return {}
    with open(LABELS, newline="") as fh:
        return {r["key"]: r for r in csv.DictReader(fh)}


def write_labels(labels: dict[str, dict]) -> None:
    LABELS.parent.mkdir(exist_ok=True)
    with open(LABELS, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(labels[k] for k in sorted(labels))


st.set_page_config(page_title="UniGuard: label fight participants", layout="wide")
st.title("Who is taking part in the fight?")
if not (CLIPS / "manifest.csv").is_file():
    st.error("No clips yet: run `python scripts/attribution_labels.py prepare` first.")
    st.stop()
clips, labels = read_manifest(), read_labels()
st.progress(len(labels) / len(clips), text=f"{len(labels)} of {len(clips)} clips labelled (30 is enough)")
if "i" not in st.session_state:
    st.session_state.i = next((n for n, c in enumerate(clips) if c["key"] not in labels), 0)
i = st.session_state.i
clip = clips[i]
ids = [x.split(":")[0] for x in clip["ids"].split()]
frames = {x.split(":")[0]: x.split(":")[1] for x in clip["ids"].split()}
done = labels.get(clip["key"], {})

st.subheader(f"Clip {i + 1} of {len(clips)}" + ("  ✓ labelled" if done else ""))
left, right = st.columns([3, 2])
left.video(str(CLIPS / f"{clip['key']}.mp4"), loop=True, autoplay=True, muted=True)
left.image(str(CLIPS / f"{clip['key']}.jpg"), caption="8 frames across the clip, with IDs", use_container_width=True)
with right:
    st.markdown("**Tick every ID of a person who takes part in the fight** (attacker or victim). "
                "One person can have several IDs over the clip: tick them all. Leave bystanders unticked.")
    prev = set(done.get("involved_ids", "").split())
    chosen = [t for t in ids if st.checkbox(f"ID {t}  (seen in {frames[t]} of 150 frames)", value=t in prev, key=f"{i}-{t}")]
    unboxed = st.checkbox("A fighter is never boxed (the tracker missed them)", value=done.get("fighter_not_boxed") == "1",
                          key=f"{i}-unboxed")
    unclear = st.checkbox("Can't tell / no fight visible in this clip", value=done.get("unclear") == "1", key=f"{i}-unclear")
    note = st.text_input("Note (optional)", value=done.get("note", ""), key=f"{i}-note")
    a, b, c = st.columns(3)
    if a.button("Save and next", type="primary"):
        labels[clip["key"]] = {"key": clip["key"], "clip": clip["clip"], "involved_ids": " ".join(chosen),
                               "fighter_not_boxed": int(unboxed), "unclear": int(unclear), "note": note,
                               "time": datetime.now().isoformat(timespec="seconds")}
        write_labels(labels)
        st.session_state.i = min(i + 1, len(clips) - 1)
        st.rerun()
    if b.button("Previous", disabled=i == 0):
        st.session_state.i = i - 1
        st.rerun()
    if c.button("Skip", disabled=i == len(clips) - 1):
        st.session_state.i = i + 1
        st.rerun()
    st.caption(f"Saved to {LABELS.relative_to(ROOT)}. Source clip: {clip['clip']}")

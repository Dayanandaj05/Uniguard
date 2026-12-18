"""Streamlit interface: analyse a video, then review the alerts it raised.

    streamlit run src/app/dashboard.py
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.actions.telegram import format_alert_message, send_telegram_alert, send_telegram_evidence

RUNS = ROOT / "outputs" / "app"
REVIEWS = RUNS / "reviews.csv"


def analyse_tab() -> None:
    upload = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
    samples = sorted((ROOT / "cache" / "distress" / "clips" / "tuning").glob("*.mp4")) \
        + sorted((ROOT / "cache" / "sample_clips").rglob("*.avi"))
    pick = st.selectbox("...or a sample clip (training / tuning data)", [None, *samples],
                        format_func=lambda p: "-" if p is None else f"{p.parent.name}/{p.name}")
    if st.button("Analyse", type="primary", disabled=upload is None and pick is None):
        folder = RUNS / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        if upload is not None:
            video = folder / f"input{Path(upload.name).suffix.lower()}"
            video.write_bytes(upload.getbuffer())
        else:
            video = pick
        with st.spinner("Tracking and scoring. This is slower than real time."):
            done = subprocess.run([sys.executable, "scripts/run_pipeline.py", str(video), "--out", str(folder)],
                                  cwd=ROOT, capture_output=True, text=True)
        if done.returncode:
            friendly = [ln for ln in done.stderr.splitlines() if ln.startswith("error:")]
            st.error(friendly[-1][len("error: "):] if friendly else done.stderr[-2000:])
        else:
            st.session_state["run"] = str(folder)
    if "run" in st.session_state:
        show_run(Path(st.session_state["run"]))


def show_run(folder: Path) -> None:
    result = json.loads((folder / "alerts.json").read_text())
    st.video(str(folder / "annotated.mp4"))
    levels = [w["level"] for w in result["windows"]]
    top = max(levels, key=["Normal", "Potential", "Critical"].index)
    st.subheader(f"{top}: {len(result['alerts'])} alert(s)")
    for alert in result["alerts"]:
        with st.container(border=True):
            show_alert(alert)
    if not result["alerts"]:
        st.info("Nothing crossed an alert threshold. That is not proof that nothing happened: the thresholds "
                "are set for few false alarms and miss some events.")
    st.markdown("**Scores over time**")
    st.line_chart({"violence": [w.get("violence_score") or 0.0 for w in result["windows"]],
                   "fall (0 unless over its threshold)": [w.get("fall_score") or 0.0 for w in result["windows"]]})
    st.dataframe([{"from (s)": round(w["start_frame"] / result["fps"], 1),
                   "to (s)": round(w["end_frame"] / result["fps"], 1), "level": w["level"],
                   "P(abnormal)": round(w["p_abnormal"], 2), "why": w["why"]} for w in result["windows"]])


def show_alert(alert: dict) -> None:
    """One alert with its evidence: what fired, the tagged clip, the person and the heatmap."""
    st.write(f"**{alert.get('level')}** · {alert.get('module', '')}: {alert.get('rule_fired')} "
             f"({alert.get('timestamp')})")
    who = alert.get("track_id")
    st.caption(f"Person: {'no one singled out' if who is None else 'ID ' + str(who)} "
               f"({alert.get('attribution', {}).get('attribution_label', 'unlabelled')})")
    left, right = st.columns([3, 1])
    if alert.get("clip_path") and Path(alert["clip_path"]).is_file():
        left.video(alert["clip_path"])
    if alert.get("crop_path") and Path(alert["crop_path"]).is_file():
        right.image(alert["crop_path"], caption="person image")
    if alert.get("heatmap_path") and Path(alert["heatmap_path"]).is_file():
        right.image(alert["heatmap_path"], caption="Grad-CAM: where the model looked")


def review_tab() -> None:
    done = {}
    if REVIEWS.is_file():
        with REVIEWS.open(newline="") as fh:
            done = {r["alert"]: r["verdict"] for r in csv.DictReader(fh)}
    live = st.checkbox("Send real Telegram messages (needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)",
                       disabled=not os.environ.get("TELEGRAM_BOT_TOKEN"))
    found = False
    for f in sorted(RUNS.glob("*/alerts.json"), reverse=True):
        for k, alert in enumerate(json.loads(f.read_text())["alerts"]):
            found, key = True, f"{f.parent.name}#{k}"
            with st.container(border=True):
                st.caption(f"run {f.parent.name}")
                show_alert(alert)
                if key in done:
                    st.write(f"Reviewed: **{done[key]}**")
                a, b, c = st.columns(3)
                for col, verdict in ((a, "confirmed"), (b, "false alarm")):
                    if col.button(verdict.capitalize(), key=f"{key}{verdict}"):
                        new = not REVIEWS.is_file()
                        with REVIEWS.open("a", newline="") as fh:
                            w = csv.writer(fh)
                            if new:
                                w.writerow(["alert", "verdict", "time"])
                            w.writerow([key, verdict, time.strftime("%Y-%m-%d %H:%M:%S")])
                        st.rerun()
                if c.button("Notify", key=f"{key}tg"):
                    message = format_alert_message(alert)
                    try:
                        sent = send_telegram_alert(message, dry_run=not live)
                        full = Path(alert.get("clip_path") or "").parent.parent / "annotated.mp4"
                        files = send_telegram_evidence(alert | {"video_path": str(full)}, dry_run=not live)
                        st.success(("Sent" if sent["sent"] else "Dry run, nothing sent")
                                   + f". Attachments: {', '.join(files) or 'none'}")
                        st.code(message)
                    except RuntimeError as exc:
                        st.error(str(exc))
    if not found:
        st.info("No alerts yet. Analyse a video first.")


st.set_page_config(page_title="UniGuard", layout="wide")
st.title("UniGuard")
st.caption("Violence, distress posture and suspicious activity in recorded video. "
           "A prototype: alerts ask a person to look.")
first, second = st.tabs(["Analyse", "Review alerts"])
with first:
    analyse_tab()
with second:
    review_tab()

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


def pipeline_command(video: Path, folder: Path, preset: str, high: bool) -> list[str]:
    """The run_pipeline.py command line for the chosen options."""
    cmd = [sys.executable, "scripts/run_pipeline.py", str(video), "--out", str(folder), "--preset", preset]
    return cmd + ["--high-accuracy"] if high else cmd


def analyse_tab() -> None:
    upload = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
    samples = sorted((ROOT / "cache" / "distress" / "clips" / "tuning").glob("*.mp4")) \
        + sorted((ROOT / "cache" / "sample_clips").rglob("*.avi"))
    pick = st.selectbox("...or a sample clip (training / tuning data)", [None, *samples],
                        format_func=lambda p: "-" if p is None else f"{p.parent.name}/{p.name}")
    preset = st.radio("Alert setting", ["standard", "strict"], horizontal=True,
                      help="Strict allows fewer false alarms (5% of normal clips) and misses more events; "
                           "standard allows 10% and catches more.")
    site = (ROOT / "configs" / "violence_ensemble_site.json").is_file()
    high = st.checkbox("High-accuracy violence mode (slower)", value=False,
                       help="Violence score = CATA + fine-tuned VideoMAE. Much better at finding fights, but slower, and its "
                            "false-alarm rate depends on thresholds set on this camera's normal footage "
                            "(scripts/calibrate_site.py).")
    if high:
        st.caption("Thresholds: calibrated on this camera's footage." if site else
                   "No camera calibration found: default thresholds are used, so false alarms may be higher than the setting says.")
    if st.button("Analyse", type="primary", disabled=upload is None and pick is None):
        folder = RUNS / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        if upload is not None:
            video = folder / f"input{Path(upload.name).suffix.lower()}"
            video.write_bytes(upload.getbuffer())
        else:
            video = pick
        with st.spinner("Tracking and scoring. This is slower than real time."):
            done = subprocess.run(pipeline_command(video, folder, preset, high), cwd=ROOT, capture_output=True, text=True)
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


PIPELINE = """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eeeeee", fontsize=11];
  video [label="Video"]; track [label="People tracking\\nYOLOv8-pose + DeepSORT", fillcolor="#dbe9f6"];
  v [label="Violence (paper 1)\\nCATA MobileNetV2-BiLSTM", fillcolor="#f9d9d9"];
  d [label="Distress (paper 2)\\nposture rules + fall classifier", fillcolor="#fdebc8"];
  s [label="Suspicious activity (paper 3)\\nper-person CNN-LSTM", fillcolor="#dcf0d8"];
  alert [label="Alert logic\\nNormal / Potential / Critical", fillcolor="#e6dff2"];
  ev [label="Evidence\\nclip, suspect image, Grad-CAM", fillcolor="#e6dff2"]; tg [label="Telegram + dashboard", fillcolor="#e6dff2"];
  video -> track; track -> v; track -> d; track -> s; v -> alert; d -> alert; s -> alert; alert -> ev -> tg; }"""

def _models() -> list[tuple[str, str, str, str]]:
    r = json.loads((ROOT / "configs" / "model_results.json").read_text())
    v, s, f = r["violence_cata"], r["suspicious"], r["fall"]
    return [("Violence: CATA (paper 1)", "RWF-2000", f"AUC {v['test_auc']:.3f}, F1 {v['test_f1']:.2f} on {v['n_test']} test clips (validation AUC {v['val_auc']:.3f})",
             "MobileNetV2 features + BiLSTM + temporal attention; decides violence alerts; attention and Grad-CAM explain them"),
            ("Suspicious activity: per-person CNN-LSTM (paper 3)", "UCF-Crime subset", f"AUC {s['test_auc']:.3f} on {s['n_test']} test videos",
             "Scores each tracked person; trained on video-level labels (multiple-instance learning)"),
            ("Fall classifier (paper 2)", "UR Fall + GMDCSA24; tested on CAUCAFall",
             f"F1 {f['test_f1']:.2f} (precision {f['test_precision']:.2f}, recall {f['test_recall']:.2f}) on {f['n_test']} held-out clips",
             "Random forest on pose features from the tracker"),
            ("Posture rules (paper 2)", "thresholds tuned on staged clips", "evaluated on held-out clips; no hands-over-face or raising-hands examples exist",
             "Lying down, hands over face, raising hands (held for a set time); crouching is off")]


def models_tab() -> None:
    st.graphviz_chart(PIPELINE)
    st.markdown("**Models and held-out results** (details: `notebooks/UniGuard_quantitative_analysis.ipynb`)")
    st.table([{"Model": m, "Data": d, "Result": r, "Role": n} for m, d, r, n in _models()])
    presets = ROOT / "configs" / "alert_presets.json"
    if presets.is_file():
        p = json.loads(presets.read_text())
        st.markdown("**Alert settings**")
        st.table([{"Setting": k, "False-alarm budget": f"{p[k]['false_alarm_budget']:.0%}",
                   "Violence recall (RWF val)": f"{p[k]['recall']['violence_rwf_val']:.0%}",
                   "Fall recall": f"{p[k]['recall']['fall_loso']:.0%}",
                   "Suspicious recall (UCF val)": f"{p[k]['recall']['suspicious_ucf_val']:.0%}"} for k in ("standard", "strict")])
    st.caption("Alerts ask a person to look. Few false alarms is bought with missed events.")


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
first, second, third = st.tabs(["Analyse", "Review alerts", "Pipeline and models"])
with first:
    analyse_tab()
with second:
    review_tab()
with third:
    models_tab()

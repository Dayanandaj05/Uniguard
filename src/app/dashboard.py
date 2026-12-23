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
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.app.ui_helpers import violence_reason, clip_label, clip_order, demo_results, forget_stale_run, module_label, evidence_file, fmt_ids, top_level
from src.common.paths import redact_paths
from src.actions.telegram import format_alert_message, send_telegram_alert, send_telegram_evidence

RUNS = ROOT / "outputs" / "app"
REVIEWS = RUNS / "reviews.csv"
RECENT_RUNS = 10  # the review tab loads every alert video it shows, so it stays short
DEMO = ROOT / os.environ.get("UNIGUARD_DEMO", "configs/demo.yaml")
DEMO_CLIPS = ROOT / "demo" / "clips"  # git-ignored; see demo/CLIPS.md
PINNED = yaml.safe_load(DEMO.read_text()) if DEMO.is_file() else {}
RECORDED = ROOT / PINNED.get("recorded", "cache/demo_runs")  # real runs of the demo clips made beforehand
RESULTS = ROOT / PINNED.get("results", "configs/demo_results.json")
VIDEOMAE = PINNED.get("violence_model") == "videomae"
STAGES = {"tracking": "Finding and tracking people", "models_loaded": "Loading models",
          "scoring": "Scoring 5-second windows", "annotated_video": "Writing the annotated video",
          "evidence": "Saving alert evidence"}
COLOUR = {"Normal": "#1b7f3b", "Potential": "#b26a00", "Critical": "#b3261e"}


def run_analysis(video: Path, folder: Path, extra: list[str]) -> str | None:
    """Run the pipeline with a progress bar; returns a plain error message, or None on success."""
    cmd = [sys.executable, "-u", "scripts/run_pipeline.py", str(video), "--out", str(folder), *extra]
    bar = st.progress(0.0, text=STAGES["tracking"] + " ...")
    names = list(STAGES)
    with (folder / "error.log").open("w") as err:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=err, text=True)
        for line in proc.stdout:
            if line.startswith("STAGE done "):
                done = names.index(line.split()[-1]) + 1
                bar.progress(done / len(names), text=(STAGES[names[done]] + " ...") if done < len(names) else "Done")
        proc.wait()
    bar.empty()
    if not proc.returncode:
        return None
    text = (folder / "error.log").read_text()
    friendly = [ln for ln in text.splitlines() if ln.startswith("error:")]
    return redact_paths(friendly[-1][len("error: "):]) if friendly else (
        "This video could not be analysed. Try an MP4 or AVI that plays in a normal player. Details are in "
        f"{(folder / 'error.log').relative_to(ROOT)}.")


def badge(level: str, text: str) -> None:
    st.markdown(f"<div style='background:{COLOUR[level]};color:#fff;padding:14px 20px;border-radius:8px;"
                f"font-size:1.6rem;font-weight:600'>{level.upper()} &nbsp;·&nbsp; {text}</div>", unsafe_allow_html=True)


def pipeline_command(video: Path, folder: Path, preset: str, high: bool, violence_model: str = "cata",
                     accurate_falls: bool = False) -> list[str]:
    """The run_pipeline.py command line for the chosen options."""
    cmd = [sys.executable, "scripts/run_pipeline.py", str(video), "--out", str(folder), "--preset", preset]
    if high:
        cmd.append("--high-accuracy")
    elif violence_model != "cata":
        cmd += ["--violence-model", violence_model]
    return cmd + ["--accurate-falls"] if accurate_falls else cmd


def run_details(folder: Path) -> None:
    """Timing, device, modules, thresholds and warnings of one run, from its run_log.json."""
    path = folder / "run_log.json"
    if not path.is_file():
        st.caption("No run log for this run (made before logging was added).")
        return
    log = json.loads(path.read_text())
    st.markdown(f"**Run details** · {log.get('status', '?')} · {log.get('total_s', '?')} s on {log.get('device', '?')}")
    st.caption(f"{log.get('frames', '?')} frames at {log.get('fps', 0):.0f} fps, {log.get('people_tracks', '?')} people tracked · "
               f"setting: {log.get('preset', '?')}")
    if log.get("modules"):
        st.table({"module": list(log["modules"]), "state": list(log["modules"].values())})
    if log.get("stages_s"):
        st.caption("Seconds per stage: " + ", ".join(f"{k} {v}" for k, v in log["stages_s"].items()))
    if log.get("thresholds"):
        st.caption("Thresholds: " + ", ".join(f"{k.replace('_', ' ')} {v:.3f}" for k, v in log["thresholds"].items()
                                                if v is not None))
    for w in log.get("warnings", []):
        st.caption(f"warning: {w}")
    for n in log.get("notes", []):
        st.caption(f"note: {n}")


def other_models() -> list[str]:
    """Experimental options outside the pinned demo, kept behind one expander."""
    choices = {"CATA (paper 1)": "cata", "CATA + VideoMAE (benchmark, slower)": "videomae"}
    if (ROOT / "configs" / "vit_cata.json").is_file():
        choices["Fine-tuned CLIP + CATA head"] = "vit"
    vmodel = choices[st.radio("Violence model", list(choices))]
    preset = st.radio("Alert setting", ["standard", "strict"], horizontal=True)
    falls_ok = (ROOT / "cache" / "fall" / "fall_classifier_v8m.joblib").is_file() and (ROOT / "weights" / "yolov8m-pose.pt").is_file()
    accurate = st.checkbox("Larger pose model for falls", value=False, disabled=not falls_ok)
    return pipeline_command(Path("x"), Path("y"), preset, vmodel == "videomae",
                            "vit" if vmodel == "vit" else "cata", accurate)[5:]


def analyse_tab() -> None:
    clips = sorted([*DEMO_CLIPS.glob("*.mp4"), *DEMO_CLIPS.glob("*.avi")], key=clip_order)
    left, right = st.columns(2)
    pick = left.selectbox("Prepared clip", [None, *clips],
                          format_func=lambda p: "Choose a clip" if p is None else clip_label(p.stem, VIDEOMAE))
    upload = right.file_uploader("or upload a video", type=["mp4", "avi", "mov", "mkv"])
    with st.expander("Other models (not part of the demo)"):
        use_other = st.checkbox("Use these instead of the demo settings", value=False)
        extra = other_models()
    if not use_other:
        extra = ["--config", str(DEMO)] if DEMO.is_file() else ["--preset", "standard"]
    forget_stale_run(st.session_state, (str(pick), getattr(upload, "file_id", None)))
    a, b = st.columns([1, 4])
    recorded = None if pick is None or upload is not None else RECORDED / pick.stem
    if a.button("Analyse", type="primary", disabled=upload is None and pick is None, use_container_width=True):
        folder = RUNS / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        if upload is not None:
            video = folder / f"input{Path(upload.name).suffix.lower()}"
            video.write_bytes(upload.getbuffer())
        else:
            video = pick
        st.session_state.pop("run", None)
        error = run_analysis(video, folder, extra)
        if error:
            st.error(error)
        else:
            st.session_state.update(run=str(folder), recorded=False)
    if recorded is not None and (recorded / "alerts.json").is_file():
        if b.button("Show recorded run"):
            st.session_state.update(run=str(recorded), recorded=True)
    if "run" in st.session_state:
        show_run(Path(st.session_state["run"]))


def reason(alert: dict) -> str:
    """One plain sentence built only from the alert's own recorded signals."""
    scores = alert.get("expert_scores", {})
    who = fmt_ids(alert.get("track_id"), alert.get("later_track_ids"))
    cue = str(alert.get("cue") or "")
    module = module_label(alert).lower()
    if cue == "fall":
        return f"The fall classifier scored {scores.get('fall', 0):.2f} on the pose sequence of {who}."
    if module.startswith("violence"):
        return violence_reason(scores.get("violence", 0), (alert.get("track_id"), alert.get("later_track_ids")))
    if module.startswith("suspicious"):
        return (f"The per-person model scored {who} {scores.get('suspicious', 0):.2f}; its closest class is "
                f"{str(alert.get('category', '')).lower()}. It learnt from video-level labels, so treat this as a hint.")
    return f"A posture rule ({cue.replace('_', ' ')}) held for {who}."


def load_run(folder: Path) -> dict | None:
    """A run's alerts.json, or None (with a message) when the run has been deleted from disk."""
    if not (folder / "alerts.json").is_file():
        st.warning(f"The run {folder.name} is no longer on this computer. Analyse the video again.")
        return None
    return json.loads((folder / "alerts.json").read_text())


def show_run(folder: Path) -> None:
    result = load_run(folder)
    if result is None:
        return
    top = top_level(result)
    if st.session_state.get("recorded"):
        st.info("Recorded run: processed earlier on this computer by the same pipeline.")
    n = len(result["alerts"])
    names = sorted({module_label(a) for a in result["alerts"]})
    badge(top, f"{n} alert(s): {', '.join(names)}" if n else "no alert")
    if not n:
        st.caption("Nothing crossed an alert threshold. That is not proof that nothing happened.")
    video, chart = st.columns([1, 1])
    if (folder / "annotated.mp4").is_file():
        video.video(str(folder / "annotated.mp4"))
    else:
        video.warning("The annotated video of this run has been deleted. Run the analysis again to rebuild it.")
    with chart:
        st.markdown("**Scores over time** (dashed line: violence threshold)")
        st.altair_chart(score_chart(result, folder), use_container_width=True)
        for alert in result["alerts"]:
            st.markdown(f"**{alert.get('level')}** · {module_label(alert)} · {alert.get('timestamp')}")
        if n:
            st.caption("Open the Alert details tab for the evidence.")
    with st.expander("Windows and run details"):
        st.dataframe([{"from (s)": round(w["start_frame"] / result["fps"], 1),
                       "to (s)": round(w["end_frame"] / result["fps"], 1), "level": w["level"],
                       "why": w["why"]} for w in result["windows"]], hide_index=True)
        run_details(folder)


def details_tab() -> None:
    if "run" not in st.session_state:
        st.info("Analyse a clip first, then its alerts appear here.")
        return
    folder = Path(st.session_state["run"])
    result = load_run(folder)
    if result is None:
        return
    alerts = result["alerts"]
    if not alerts:
        st.info("The current run raised no alert.")
    for alert in alerts:
        with st.container(border=True):
            show_alert(alert, folder)


def score_chart(result: dict, folder: Path):
    """Window scores on a fixed 0-1 axis (an auto-scaled axis made 0.001 look like a rising score)."""
    import altair as alt
    import pandas as pd

    names = {"violence_score": "violence", "fall_score": "fall", "suspicious_score": "suspicious (top person)"}
    rows = [{"time (s)": round(w["end_frame"] / result["fps"], 1), "score": float(w.get(k) or 0.0), "module": label}
            for w in result["windows"] for k, label in names.items() if k in w]
    lines = alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
        x=alt.X("time (s):Q", axis=alt.Axis(format=".1f")), y=alt.Y("score:Q", title="score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("module:N", scale=alt.Scale(domain=list(names.values()), range=["#d62728", "#1f77b4", "#ff7f0e"])))
    log = folder / "run_log.json"
    t1 = json.loads(log.read_text()).get("thresholds", {}).get("violence_potential") if log.is_file() else None
    if t1 is None:
        return lines
    rule = alt.Chart(pd.DataFrame({"t": [t1]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y=alt.Y("t:Q", title="score"))
    return lines + rule


def show_alert(alert: dict, folder: Path) -> None:
    """One alert with its evidence: what fired, the tagged clip, the person and the heatmap."""
    scores = ", ".join(f"{k} {v:.2f}" for k, v in alert.get("expert_scores", {}).items())
    st.markdown(f"### {alert.get('level')} · {module_label(alert)}")
    st.markdown(f"**Time** {alert.get('timestamp', '').replace('video+', '')} &nbsp; **Score** {scores}")
    st.write(reason(alert))
    st.caption(f"Person: {fmt_ids(alert.get('track_id'), alert.get('later_track_ids'))} "
               f"({alert.get('attribution', {}).get('attribution_label', 'unlabelled')})")
    clip, crop, heat = (evidence_file(folder, alert.get(k)) for k in ("clip_path", "crop_path", "heatmap_path"))
    if not (clip or crop or heat):
        st.caption("No evidence files for this alert.")
    left, right = st.columns([2, 1])
    if clip:
        left.video(str(clip))
    if crop:
        right.image(str(crop), caption="person image", width=220)
    if heat:
        right.image(str(heat), caption="Gradient heatmap: where the model looked")


PIPELINE = """digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eeeeee", fontsize=11];
  video [label="Video"]; track [label="People tracking\\nYOLOv8-pose + DeepSORT", fillcolor="#dbe9f6"];
  v [label="Violence (paper 1)\\nCATA MobileNetV2-BiLSTM", fillcolor="#f9d9d9"];
  d [label="Distress (paper 2)\\nposture rules + fall classifier", fillcolor="#fdebc8"];
  s [label="Suspicious activity (paper 3)\\nper-person CNN-LSTM", fillcolor="#dcf0d8"];
  alert [label="Alert logic\\nNormal / Potential / Critical", fillcolor="#e6dff2"];
  ev [label="Evidence\\nclip, person image, Grad-CAM", fillcolor="#e6dff2"]; tg [label="Telegram + dashboard", fillcolor="#e6dff2"];
  video -> track; track -> v; track -> d; track -> s; v -> alert; d -> alert; s -> alert; alert -> ev -> tg; }"""

def results_tab() -> None:
    path = RESULTS
    if not path.is_file():
        st.info("No results file yet: run python scripts/demo/build_results.py.")
        return
    r = json.loads(path.read_text())
    rows, note = demo_results(r)
    pct = lambda row, k: f"{row[k]:.0%}" if k in row else "-"
    st.markdown("**Measured results** (accuracy on data the model was not trained on)")
    st.table([{"Category": x["category"], "Model": x["model"], "Dataset": x["dataset"], "Clips": x["n"],
               "Protocol": x["protocol"], "Accuracy": pct(x, "accuracy"), "Balanced": pct(x, "balanced_accuracy"),
               "Recall": pct(x, "recall"), "False alarms": pct(x, "false_alarm_rate"),
               "Majority guess": pct(x, "majority_baseline")} for x in rows])
    f = r["fall_training_loso"]
    st.caption(f"Fall threshold was chosen on training data: recall {f['recall']:.0%} at {f['false_alarm_rate']:.0%} "
               f"false alarms (leave one subject out, {f['n']} clips).")
    st.markdown("**What the three source papers report** (their own protocols, so not directly comparable)")
    st.table([{"Paper": p["paper"], "Dataset": p["dataset"], "Reported": p["reported"]} for p in r["papers"]])
    st.warning(note)


PARTS = [
    ("Paper 1: violence", "MobileNetV2 frame features, BiLSTM and motion-aware temporal attention (our reading of the abstract)."),
    ("Paper 2: distress", "Posture from body keypoints: a fall classifier and posture rules; alerts to Telegram. Gender detection left out."),
    ("Paper 3: suspicious activity", "YOLOv8 people, DeepSORT tracks, a CNN-LSTM per person, Grad-CAM heatmaps."),
    ("Built here", "One shared front-end, window scoring, the Normal / Potential / Critical alert logic, evidence clips, review queue."),
]


def how_tab() -> None:
    pipeline, parts = PIPELINE, PARTS
    if VIDEOMAE:
        pipeline = (pipeline.replace("CATA MobileNetV2-BiLSTM", "fine-tuned VideoMAE-Base")
                    .replace("person image, Grad-CAM", "person image, heatmap"))
        parts = [("Paper 1: violence", "A fine-tuned VideoMAE-Base video transformer replaces the paper's MobileNetV2 and "
                  "attention design (a stated change; the CATA reproduction is the fallback)."), *PARTS[1:]]
    st.graphviz_chart(pipeline, use_container_width=True)
    st.table([{"Part": a, "What it does": b} for a, b in parts])
    st.caption("Alerts ask a person to look. Fewer false alarms is bought with missed events.")


def review_tab() -> None:
    done = {}
    if REVIEWS.is_file():
        with REVIEWS.open(newline="") as fh:
            done = {r["alert"]: r["verdict"] for r in csv.DictReader(fh)}
    live = st.checkbox("Send real Telegram messages (off: dry run)", value=False,
                       disabled=not os.environ.get("TELEGRAM_BOT_TOKEN"))
    found = False
    runs = sorted(RUNS.glob("*/alerts.json"), reverse=True)
    if len(runs) > RECENT_RUNS:
        st.caption(f"Showing the {RECENT_RUNS} most recent of {len(runs)} runs.")
    for f in runs[:RECENT_RUNS]:
        for k, alert in enumerate(json.loads(f.read_text())["alerts"]):
            found, key = True, f"{f.parent.name}#{k}"
            with st.container(border=True):
                st.caption(f"run {f.parent.name}")
                show_alert(alert, f.parent)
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
                    alert = alert | {k: str(p) if (p := evidence_file(f.parent, alert.get(k))) else None
                                     for k in ("clip_path", "crop_path")}
                    try:
                        sent = send_telegram_alert(message, dry_run=not live)
                        full = f.parent / "annotated.mp4"
                        files = send_telegram_evidence(alert | {"video_path": str(full)}, dry_run=not live)
                        st.success(("Sent" if sent["sent"] else "Dry run, nothing sent")
                                   + f". Attachments: {', '.join(files) or 'none'}")
                        st.code(message)
                    except RuntimeError as exc:
                        st.error(redact_paths(str(exc)))
    if not found:
        st.info("No alerts yet. Analyse a video first.")


st.set_page_config(page_title="UniGuard", layout="wide")
st.markdown("<style>[data-testid='stToolbar'],footer{display:none} .block-container{padding-top:2.2rem}</style>",
            unsafe_allow_html=True)
st.title("UniGuard")
st.caption("Violence, distress posture and suspicious activity in recorded video. A prototype: alerts ask a person to look.")
tabs = st.tabs(["Live analysis", "Alert details", "Results", "How it works", "Review"])
for tab, draw in zip(tabs, (analyse_tab, details_tab, results_tab, how_tab, review_tab)):
    with tab:
        draw()

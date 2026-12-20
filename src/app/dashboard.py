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
from src.app.ui_helpers import module_label, evidence_file, fmt_ids, top_level
from src.actions.telegram import format_alert_message, send_telegram_alert, send_telegram_evidence

RUNS = ROOT / "outputs" / "app"
REVIEWS = RUNS / "reviews.csv"
RECENT_RUNS = 10  # the review tab loads every alert video it shows, so it stays short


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
    choices = {"CATA (paper 1, default)": "cata"}
    if (ROOT / "configs" / "vit_cata.json").is_file():
        choices["Fine-tuned CLIP + CATA head (more accurate, slower)"] = "vit"
    choices["CATA + VideoMAE (high accuracy, slowest)"] = "videomae"
    vmodel = choices[st.radio("Violence model", list(choices), help=(
        "CATA is the paper-1 reproduction. The fine-tuned CLIP keeps our CATA head but swaps MobileNetV2 for a CLIP ViT-B/16 "
        "whose last two blocks were trained on RWF-2000 (experiments E14, E15b): it found more fights with fewer false alarms on "
        "RLVS, a dataset it never saw (numbers in the Pipeline and models tab). VideoMAE is the strongest benchmark; its thresholds should be "
        "set on this camera's normal footage (scripts/calibrate_site.py)."))]
    high = vmodel == "videomae"
    if high:
        st.caption("Thresholds: calibrated on this camera's footage." if site else
                   "No camera calibration found: default thresholds are used, so false alarms may be higher than the setting says.")
    falls_ok = (ROOT / "cache" / "fall" / "fall_classifier_v8m.joblib").is_file() and (ROOT / "weights" / "yolov8m-pose.pt").is_file()
    accurate_falls = st.checkbox("Accurate fall detection (yolov8m, about 2x slower tracking)", value=False, disabled=not falls_ok,
                                 help="Larger pose model with its own fall classifier (experiment E10): more falls found at the "
                                      "same false-alarm rate on our fall clips; the other modules were tuned on the default model.")
    if st.button("Analyse", type="primary", disabled=upload is None and pick is None):
        folder = RUNS / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        if upload is not None:
            video = folder / f"input{Path(upload.name).suffix.lower()}"
            video.write_bytes(upload.getbuffer())
        else:
            video = pick
        with st.spinner("Tracking and scoring. This is slower than real time."):
            done = subprocess.run(pipeline_command(video, folder, preset, high, vmodel if vmodel in ("vit", "ensemble") else "cata", accurate_falls), cwd=ROOT, capture_output=True, text=True)
        if done.returncode:
            (folder / "error.log").write_text(done.stderr)
            friendly = [ln for ln in done.stderr.splitlines() if ln.startswith("error:")]
            st.error(friendly[-1][len("error: "):] if friendly else done.stderr[-2000:])
        else:
            st.session_state["run"] = str(folder)
    if "run" in st.session_state:
        show_run(Path(st.session_state["run"]))


def show_run(folder: Path) -> None:
    result = json.loads((folder / "alerts.json").read_text())
    top = top_level(result)
    colour = {"Normal": "green", "Potential": "orange", "Critical": "red"}[top]
    st.subheader(f":{colour}[{top}] · {len(result['alerts'])} alert(s)")
    if not result["alerts"]:
        st.info("Nothing crossed an alert threshold. That is not proof that nothing happened: the thresholds "
                "are set for few false alarms and miss some events.")
    video, details = st.columns([3, 2])
    video.video(str(folder / "annotated.mp4"))
    with details:
        run_details(folder)
    for alert in result["alerts"]:
        with st.container(border=True):
            show_alert(alert, folder)
    st.markdown("**Scores over time** (each point is one 5 s window, drawn at its end; dashed line: violence alert threshold)")
    st.altair_chart(score_chart(result, folder), use_container_width=True)
    if len(result["windows"]) > 1:
        st.caption("An alert needs two high-scoring windows in a row, so the first window of a fight stays Normal.")
    st.dataframe([{"from (s)": round(w["start_frame"] / result["fps"], 1),
                   "to (s)": round(w["end_frame"] / result["fps"], 1), "level": w["level"],
                   "P(abnormal)": f"{w['p_abnormal']:.2f}", "why": w["why"]} for w in result["windows"]],
                 hide_index=True)


def score_chart(result: dict, folder: Path):
    """Window scores on a fixed 0-1 axis (an auto-scaled axis made 0.001 look like a rising score)."""
    import altair as alt
    import pandas as pd

    names = {"violence_score": "violence", "fall_score": "fall", "suspicious_score": "suspicious (top person)"}
    rows = [{"time (s)": round(w["end_frame"] / result["fps"], 1), "score": float(w.get(k) or 0.0), "module": label}
            for w in result["windows"] for k, label in names.items() if k in w]
    lines = alt.Chart(pd.DataFrame(rows)).mark_line(point=True).encode(
        x=alt.X("time (s):Q"), y=alt.Y("score:Q", title="score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("module:N", scale=alt.Scale(domain=list(names.values()), range=["#d62728", "#1f77b4", "#ff7f0e"])))
    log = folder / "run_log.json"
    t1 = json.loads(log.read_text()).get("thresholds", {}).get("violence_potential") if log.is_file() else None
    if t1 is None:
        return lines
    rule = alt.Chart(pd.DataFrame({"t": [t1]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y=alt.Y("t:Q", title="score"))
    return lines + rule


def show_alert(alert: dict, folder: Path) -> None:
    """One alert with its evidence: what fired, the tagged clip, the person and the heatmap."""
    st.write(f"**{alert.get('level')}** · {module_label(alert)}: {alert.get('rule_fired')} "
             f"({alert.get('timestamp')})")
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
        right.image(str(heat), caption="Grad-CAM: where the model looked")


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
    rows = optional_mode_rows()
    if rows:
        st.markdown("**Optional modes** (off by default; each passed a rule written before its results, `docs/IMPROVE_PLAN.md`)")
        st.table(rows)


def _json(pattern: str) -> dict | None:
    hits = sorted((ROOT / "outputs" / "experiments").glob(pattern))
    return json.loads(hits[-1].read_text()) if hits else None


def optional_mode_rows() -> list[dict[str, str]]:
    """Headline numbers of the optional modes, read from their experiment files (nothing typed by hand)."""
    rows = []
    e15b, e15b_rlvs = _json("*_e15b_clip_ft/summary.json"), _json("*_e15b_clip_ft/rlvs.json")
    e12 = _json("*_e12_rlvs_ensemble/summary.json")
    if e15b and e15b_rlvs and e12:
        ft, live, r = e15b["scorers"]["ft"], e15b["scorers"]["live"], e15b_rlvs["rlvs_test"]
        r_c = e12["cata_at_live_threshold"]["rlvs_test"]
        rows.append({"Mode": "Fine-tuned CLIP + CATA head", "Result": (
            f"RWF validation AUC {ft['val_auc']:.3f} vs CATA {live['val_auc']:.3f}; recall at the same 10% false-alarm budget "
            f"{ft['recall_at_budget']:.0%} vs {live['recall_at_budget']:.0%}; RLVS (unseen) {r['recall']:.0%} at "
            f"{r['false_alarm_rate']:.0%} false alarms vs CATA {r_c['recall']:.0%} at {r_c['false_alarm_rate']:.0%}; MEVA alerts "
            f"{ft['meva_violence_alerts']}"),
            "Cost": "no RWF test number (test reads used up); deviation from paper 1; no spatial heatmap; thresholds not per camera"})
    e13 = _json("*_e13_second_test/summary.json")
    if e13 and e12:
        ens, cata = e13["ensemble"]["standard"], e13["cata"]["standard"]
        r_e, r_c = e12["ensemble"]["rlvs_test"], e12["cata_at_live_threshold"]["rlvs_test"]
        rows.append({"Mode": "CATA + frozen CLIP ensemble (superseded, CLI only)", "Result": (
            f"RWF test AUC {e13['auc']['ens']['auc']:.3f} vs CATA {e13['auc']['cata']['auc']:.3f}; standard setting recall "
            f"{ens['recall']:.0%} at {ens['false_alarm_rate']:.0%} false alarms vs {cata['recall']:.0%} at "
            f"{cata['false_alarm_rate']:.0%}; RLVS (unseen) {r_e['recall']:.0%} at {r_e['false_alarm_rate']:.0%} vs "
            f"{r_c['recall']:.0%} at {r_c['false_alarm_rate']:.0%}"),
            "Cost": "CLIP runs on every window; deviation from paper 1; thresholds not calibrated per camera"})
    e10 = _json("*_e10_fall_v8m/summary.json")
    e7 = _json("*_e7_pose_models/summary.json")
    if e10 and e7:
        v8m, v8n = e10["settings"]["live"], e7["models"]["yolov8n"]
        rows.append({"Mode": "Accurate fall detection (yolov8m)", "Result": (
            f"fall recall at 5% false alarms {v8m['recall_at_5pct_fpr']:.0%} vs {v8n['recall_at_5pct_fpr']:.0%} "
            f"(leave one subject out, 230 clips); MEVA fall alerts {v8m['meva_fall_alerts']} vs {e10['live_meva_fall_alerts']}"),
            "Cost": "about 2x slower tracking; narrow pass (about 9 of 109 falls)"})
    return rows


def review_tab() -> None:
    done = {}
    if REVIEWS.is_file():
        with REVIEWS.open(newline="") as fh:
            done = {r["alert"]: r["verdict"] for r in csv.DictReader(fh)}
    live = st.checkbox("Send real Telegram messages (needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)",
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

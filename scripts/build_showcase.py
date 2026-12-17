"""Build outputs/showcase/index.html: demo videos, result tables and Grad-CAM images.

Every number is read from outputs/results/*.json; nothing is typed in by hand. Rerun any time.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

RESULTS = Path("outputs/results")
OUT = Path("outputs/showcase")


def load(name: str) -> dict | None:
    f = RESULTS / name
    return json.loads(f.read_text()) if f.is_file() else None


def table(title: str, source: str, head: list[str], rows: list[list]) -> str:
    cell = lambda v: f"{v:.2f}" if isinstance(v, float) else html.escape(str(v))
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>" for r in rows)
    return (f"<h3>{html.escape(title)}</h3><table><tr>" + "".join(f"<th>{h}</th>" for h in head)
            + f"</tr>{body}</table><p class=src>From outputs/results/{source}</p>")


def results_html() -> str:
    parts = []
    if d := load("category_fusion_ft_cv.json"):
        old = load("e2_videomae_summary.json")
        ft = load("finetune_history.json")
        rows = [["Fine-tuned VideoMAE (in use; epoch chosen on these clips)", ft["history"][-1]["val_auc"]],
                ["Fusion of it with our BiLSTM (rejected)", d["auc"]["violence"]]]
        if old:
            rows.insert(0, ["Pretrained VideoMAE (before)", old["val"]["maxF1"]["auc"]])
        parts.append(table("Violence models on validation clips (test run pending)",
                           "finetune_history.json, category_fusion_ft_cv.json", ["Model", "AUC"], rows))
    if d := load("e3_ucf.json"):
        parts.append(table("Crime categories on UCF-Crime test videos", "e3_ucf.json", ["Class", "F1", "AUC"],
                           [[c, m["f1"], m["auc_one_vs_rest"]] for c, m in d["per_class"].items()]))
    if d := load("pose_rules_heldout.json"):
        rows = [["fall", d["fall"]["precision"], d["fall"]["recall"]]]
        rows += [[f"{r} ({s})", m["precision"], m["recall"]] for r in ("crouch", "aggressive_motion")
                 for s, m in d[r].items()]
        parts.append(table("Pose rules on held-out subjects", "pose_rules_heldout.json",
                           ["Rule", "Precision", "Recall"], rows))
    if d := load("fall_classifier_cv.json"):
        parts.append(table("Fall classifier (cross-validation)", "fall_classifier_cv.json",
                           ["Method", "Recall", "Precision", "False positive rate"],
                           [[k, d[k]["recall"], d[k]["precision"], d[k]["false_positive_rate"]]
                            for k in ("classifier", "rule_in_sample")]))
    if d := load("fall_heldout_cauca.json"):
        parts.append(table("Falls on new held-out data (CAUCAFall, 100 clips)", "fall_heldout_cauca.json",
                           ["Method", "Precision", "Recall", "F1"],
                           [[k, d[k]["precision"], d[k]["recall"], d[k]["f1"]] for k in ("classifier", "rule")]))
    if d := load("false_alarms_current.json"):
        parts.append(table("False alarms on normal school footage (small sample)", "false_alarms_current.json",
                           ["Hours", "Alerts", "Alerts per hour"],
                           [[d["hours"], d["alerts"]["full"], d["alerts_per_hour"]["full"]]]))
    return "".join(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rel = lambda p: html.escape(os.path.relpath(p, OUT))
    demos = ""
    for folder in sorted(Path("outputs/demos").glob("*")):
        video, alerts = folder / "annotated.mp4", folder / "alerts.json"
        if not (video.is_file() and alerts.is_file()):
            continue
        levels = [w["level"] for w in json.loads(alerts.read_text())["windows"]]
        top = max(levels, key=["Normal", "Potential", "Critical"].index)
        demos += (f"<figure><video controls preload=metadata src='{rel(video)}'></video>"
                  f"<figcaption>{html.escape(folder.name)}: <b class={top}>{top}</b></figcaption></figure>")
    cams = "".join(f"<figure><img src='{rel(p)}'><figcaption>{html.escape(p.stem)}</figcaption></figure>"
                   for p in sorted(Path("outputs/gradcam").glob("*.jpg")))
    (OUT / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>UniGuard progress</title><style>"
        "body{font:15px system-ui;max-width:1000px;margin:2em auto;padding:0 1em}video,img{width:100%}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:1em}figure{margin:0}"
        "td,th{border:1px solid #ccc;padding:4px 10px}table{border-collapse:collapse}.src{color:#777;font-size:12px}"
        ".Critical{color:#c00}.Potential{color:#b70}.Normal{color:#080}</style>"
        "<h1>UniGuard: work in progress</h1><p>Violence and distress detection on recorded video. Clips are from "
        "public research datasets; not for redistribution. Not real time.</p>"
        f"<h2>Demos</h2><p><b>These clips come from data used to train or tune the models. They show how the system "
        "behaves, not how accurate it is; accuracy figures are in the tables below.</b></p><div class=grid>{demos}</div><h2>Where the violence model looks (Grad-CAM)</h2>"
        "<p>It is focused in some frames and misses the action in others.</p>"
        f"{cams}<h2>Results so far</h2>{results_html()}")
    print(OUT / "index.html")


if __name__ == "__main__":
    main()

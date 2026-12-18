"""Build notebooks/UniGuard_quantitative_analysis.ipynb.

The results are read from outputs/results and cache/kaggle_runs at build time and embedded in the notebook's
first code cell (with the source file of each block), so the notebook runs anywhere with pandas + matplotlib.
No ipykernel is needed here: the code cells are executed in-process and their outputs are stored in the file.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf

R = Path("outputs/results")
K = Path("cache/kaggle_runs")


def js(p: Path) -> dict:
    return json.loads(p.read_text())


def e1_table() -> dict:
    out = {}
    for line in (R / "e1_test_table.csv").read_text().splitlines()[3:]:
        c = line.split(",")
        if c[1] == "maxF1":
            v = [float(x) for x in c[2:]]
            out[c[0]] = dict(auc=v[0], auc_std=v[1], accuracy=v[2], precision=v[4], recall=v[6], f1=v[8], f1_std=v[9])
    return out


def results() -> dict:
    final = js(R / "final_rwf_test.json")
    rwf = js(K / "cata-rwf/out/cata_rwf.json")["results"]
    rlvs = js(K / "cata-rlvs2/out/cata_rlvs.json")["results"]
    sp = js(R / "speed.json")
    return {
        "e1_bilstm_rwf_test": {"source": "outputs/results/e1_test_table.csv (mean of 3 seeds, max-F1 threshold from validation)", "data": e1_table()},
        "final_rwf_test": {"source": "outputs/results/final_rwf_test.json (run once, commit 70cba30, 5% alert settings)",
                           "data": {k: final[k] for k in ("n", "frozen_thresholds", "scorers", "pipeline")}},
        "paper1_rwf_val": {"source": "cache/kaggle_runs/cata-rwf/out/cata_rwf.json", "data": {k: v["val"] for k, v in rwf.items()}},
        "paper1_rlvs": {"source": "cache/kaggle_runs/cata-rlvs2/out/cata_rlvs.json", "data": {k: v for k, v in
                        {n: {"val": r["val"], "test": r["test"]} for n, r in rlvs.items()}.items()}},
        "videomae_pretrained": {"source": "outputs/results/e2_videomae_summary.json", "data": js(R / "e2_videomae_summary.json")["test"]["maxF1"]},
        "suspicious_ucf": {"source": "outputs/results/e4_person_crime.json", "data": js(R / "e4_person_crime.json")},
        "fall_caucafall": {"source": "outputs/results/fall_heldout_cauca.json", "data": js(R / "fall_heldout_cauca.json")},
        "pose_rules": {"source": "outputs/results/pose_rules_heldout.json", "data": {k: js(R / "pose_rules_heldout.json")[k] for k in ("fall", "crouch")}},
        "emotion_fer": {"source": "outputs/results/emotion_fer2013.json", "data": {k: js(R / "emotion_fer2013.json")[k] for k in ("test_accuracy", "test_macro_f1", "n_test")}},
        "ucf_video_level": {"source": "outputs/results/e3_ucf.json", "data": {k: js(R / "e3_ucf.json")[k] for k in ("test_accuracy", "test_macro_f1", "anomaly_vs_normal_auc", "test_counts")}},
        "budget_sweep": {"source": "outputs/results/alarm_budget_sweep.json", "data": js(R / "alarm_budget_sweep.json")["rows"]},
        "meva_replay": {"source": "outputs/results/alarm_replay_budget.json", "data": {b: v["meva_normal"] for b, v in js(R / "alarm_replay_budget.json")["budgets"].items()}},
        "faithfulness": {"source": "outputs/results/faithfulness.json", "data": js(R / "faithfulness.json")},
        "speed": {"source": "outputs/results/speed.json (M4, all modules, 720p)", "data": [c["end_to_end_fps"] for c in sp["clips"]]},
    }


MD, CODE = "md", "code"
cells: list[tuple[str, str]] = []


def md(t: str) -> None:
    cells.append((MD, t.strip("\n")))


def code(t: str) -> None:
    cells.append((CODE, t.strip("\n")))


md("""
# UniGuard: quantitative analysis of every model
**A unified, explainable surveillance framework built from three PSG Tech papers**
(violence detection, distress detection, suspicious-activity recognition). Daya, MCA, PSG College of Technology. Results as of 18 December 2026.

**How to read this notebook.** Every number below is loaded from a result file written by a script (the data cell lists each source).
Metrics: **precision** = of the alerts raised, the share that were right; **recall** = of the real events, the share caught;
**F1** = the balance of the two (harmonic mean); **AUC** = how well the model ranks events above non-events, independent of threshold.
**Validation** figures chose epochs and thresholds, so they are optimistic. **Test** figures are on held-out data scored once.
""")

md("""
## 1. The system in one picture
`video` → **YOLOv8-pose + DeepSORT** (who is where, with a persistent ID) → three modules in parallel:
**violence** (paper 1), **distress / posture** (paper 2), **suspicious activity** (paper 3) → **alert state machine**
(Normal / Potential / Critical) → **evidence**: tagged clip, suspect image, Grad-CAM heatmap → Telegram and dashboard.
""")

code('''
import json, math
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = json.loads(r"""@@DATA@@""")
for k, v in RESULTS.items():
    print(f"{k:22s} <- {v['source']}")
''')

md("""
## 2. Datasets and why each is used
| Dataset | What it is | Purpose |
|---|---|---|
| **RWF-2000** | 2,000 real surveillance clips, fight vs non-fight | Main violence benchmark. 1,344 train / 256 validation (split by source group) / 400 test (official val folder, scored once) |
| **RLVS** | 2,000 real-life violence / non-violence clips | Second violence set to check paper 1's claim (own 70/15/15 split) |
| **UCF-Crime (subset)** | Surveillance videos of crimes and normal footage, labelled per video | Trains and tests the per-person suspicious-activity model (410 / 111 / 197 videos) |
| **UR Fall, GMDCSA24** | Staged falls and daily activities | Tune the fall and posture detection; leave-one-subject-out validation |
| **CAUCAFall** | Staged falls plus look-alikes (kneel, sit, pick up) | Held-out test of the fall classifier |
| **UTD-MHAD, KTH** | Short human-action clips | Held-out test of crouch and arm-motion rules |
| **MEVA** | Real unscripted school-camera footage | Measures false alarms on ordinary scenes (never tuned on) |
| **FER-2013** | About 36,000 face images, 7 emotions | Emotion cue from paper 2 (trained, not used in alerts) |
""")

md("""
## 3. The models: what each does and how
**Violence (paper 1)**
- **BiLSTM heads (mean / attention / CATA)**: a frozen ImageNet MobileNetV2 turns each of 16 frames into a 1,280-number summary; a bidirectional LSTM reads the sequence in both directions; the head pools it by plain average, by learned attention, or by attention plus a motion-energy signal (CATA, our reading of paper 1's abstract). Trained on RWF-2000, 3 seeds each.
- **Paper-1 reproduction: baseline, fine-tuned, CATA (live model)**: MobileNetV2 + BiLSTM trained end to end (the fine-tuned versions also update the image backbone). *Baseline* averages over time; *CATA* adds context-aware temporal attention, so the model learns which frames and how much motion matter. CATA decides violence alerts.
- **VideoMAE (pretrained, then fine-tuned on our split)**: a large video transformer. Used only as an outside benchmark, not in the live alert path.

**Suspicious activity (paper 3)**
- **Per-person CNN-LSTM with multiple-instance learning**: crops each tracked person, extracts features per frame, and an LSTM scores the sequence. UCF-Crime labels exist only per video, so the model learns which person-clips most likely carry the crime. Grad-CAM shows where it looked.

**Distress (paper 2)**
- **Fall classifier (random forest)**: judges a fall from pose features (torso angle, drop speed, body aspect ratio, ...). A rule-only detector is the baseline.
- **Posture rules**: plain thresholds on 17 body points (lying down, crouching, hands over face, raising hands).
- **Emotion CNN (MobileNetV2)**: classifies facial emotion. Trained, but excluded from alerts because it did not separate distress on our clips.

**Shared**: YOLOv8-pose finds people and body points; DeepSORT keeps each person's ID across frames.
""")

code('''
rows = []
def add(model, dataset, split, n, m, note=""):
    rows.append({"Model": model, "Dataset": dataset, "Evaluated on": split, "n": n,
                 "Precision": m.get("precision"), "Recall": m.get("recall"), "F1": m.get("f1"),
                 "Accuracy": m.get("accuracy"), "AUC": m.get("auc"), "Note": note})

E = RESULTS["e1_bilstm_rwf_test"]["data"]
for v in ("mean", "attn", "cata"):
    add(f"BiLSTM head: {v}", "RWF-2000", "test (400)", 400, E[v], "mean of 3 seeds, max-F1 threshold")

F = RESULTS["final_rwf_test"]["data"]
S = F["scorers"]
for key, name, note in (("baseline", "Paper-1 baseline", "threshold 0.5"),
                        ("finetuned", "Paper-1 fine-tuned", "threshold 0.5"),
                        ("cata", "Paper-1 CATA (live model)", "threshold 0.5"),
                        ("cata_deployed_threshold", "CATA at live-style threshold 0.959", "strict 5% setting"),
                        ("videomae_finetuned", "VideoMAE fine-tuned (benchmark)", "threshold 0.306; unusually high, see section 6")):
    add(name, "RWF-2000", "test (400)", 400, S[key], note)
add("VideoMAE pretrained (benchmark)", "RWF-2000", "test (400)", 400, RESULTS["videomae_pretrained"]["data"], "threshold from validation")

for key, name in (("baseline", "Paper-1 baseline"), ("finetuned", "Paper-1 fine-tuned"), ("cata", "Paper-1 CATA")):
    add(name, "RLVS", "test (300)", 300, RESULTS["paper1_rlvs"]["data"][key]["test"], "threshold 0.5")

U = RESULTS["suspicious_ucf"]["data"]["test"]
n_abn = sum(v for k, v in U["n"].items() if k != "Normal"); n_nor = U["n"]["Normal"]
tp = round(U["recall_at_threshold"] * n_abn); fp = round(U["false_alarm_rate"] * n_nor)
prec = tp / (tp + fp); rec = tp / n_abn
add("Per-person CNN-LSTM (suspicious vs normal)", "UCF-Crime", f"test ({n_abn + n_nor} videos)", n_abn + n_nor,
    {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec), "auc": U["suspicious_auc"]},
    "precision and F1 derived from recall, false-alarm rate and class counts")

C = RESULTS["fall_caucafall"]["data"]
add("Fall classifier (random forest)", "CAUCAFall", "held out (100)", 100, C["classifier"])
add("Fall rule baseline", "CAUCAFall", "held out (100)", 100, C["rule"])
P = RESULTS["pose_rules"]["data"]
add("Posture rule: fall", "GMDCSA24 subj. 1, 4", "held out (69)", 69, P["fall"])
add("Posture rule: crouch", "UTD-MHAD", "held out (58)", 58, P["crouch"]["utd"])

PL = F["pipeline"]
for key, name in (("violence_alert", "System: violence alerts"), ("suspicious_alert", "System: suspicious alerts"),
                  ("distress_alert", "System: distress alerts"), ("any_alert", "System: any alert")):
    add(name, "RWF-2000", "test (400)", 400, PL[key], "fights vs non-fights; distress is not meant to fire on fights" if "distress" in key else "strict 5% settings")

master = pd.DataFrame(rows)
pd.options.display.float_format = "{:.3f}".format
display(master.drop(columns=["Note"]))
''')

md("""
## 4. Precision, recall and F1 on held-out data
""")

code('''
PAL = {"Precision": "#1f77b4", "Recall": "#d62728", "F1": "#2ca02c"}
def bars(df, title, fname=None):
    df = df.set_index("Model")[["Precision", "Recall", "F1"]].dropna(how="all")
    ax = df.plot.bar(figsize=(11, 4.6), color=[PAL[c] for c in df.columns], width=0.8)
    ax.set_ylim(0, 1.2); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.set_ylabel("score"); ax.set_title(title)
    ax.grid(axis="y", alpha=.3); ax.legend(loc="upper center", ncol=3)
    plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.show()

viol = master[(master["Dataset"] == "RWF-2000") & (~master["Model"].str.startswith(("System", "BiLSTM")))]
bars(viol, "Violence on the RWF-2000 test set (400 clips)")
''')

code('''
others = master[master["Model"].str.contains("Per-person|Fall|Posture|BiLSTM head")]
bars(others, "Other models on their held-out sets")
''')

code('''
sysd = master[master["Model"].str.startswith("System")]
bars(sysd, "Whole system on RWF-2000 test (strict 5% alert settings)")
''')

md("""
## 5. Confusion matrices (rows = truth, columns = prediction)
""")

code('''
import numpy as np
cms = [("CATA at 0.5 (RWF test)", S["cata"]["confusion_matrix"], ["no fight", "fight"]),
       ("VideoMAE fine-tuned (RWF test)", S["videomae_finetuned"]["confusion_matrix"], ["no fight", "fight"]),
       ("System: any alert (RWF test)", PL["any_alert"]["confusion_matrix"], ["no alert", "alert"]),
       ("Fall classifier (CAUCAFall)", C["classifier"]["confusion_matrix"], ["no fall", "fall"])]
fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, (t, m, lab) in zip(axs, cms):
    m = np.array(m); ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], lab); ax.set_yticks([0, 1], lab); ax.set_title(t, fontsize=9)
plt.tight_layout(); plt.show()
''')

md("""
## 6. Violence detection: analysis
""")

code('''
V = RESULTS["paper1_rwf_val"]["data"]
gap = pd.DataFrame({"Validation AUC": {k: V[k]["auc"] for k in V}, "Test AUC": {k: S[k]["auc"] for k in V}})
gap["Drop"] = gap["Validation AUC"] - gap["Test AUC"]
display(gap)
ax = gap[["Validation AUC", "Test AUC"]].plot.bar(figsize=(6.5, 3.6), color=["#9ecae1", "#08519c"])
ax.set_ylim(0.7, 1); ax.set_title("Paper-1 variants on RWF-2000: validation vs test AUC"); ax.grid(axis="y", alpha=.3)
plt.xticks(rotation=0); plt.tight_layout(); plt.show()
print(f"CATA had the best validation AUC ({V['cata']['auc']:.3f}) but on test its AUC is {S['cata']['auc']:.3f}, level with fine-tuned ({S['finetuned']['auc']:.3f}); the baseline is lower ({S['baseline']['auc']:.3f}).")
print(f"The three BiLSTM heads on frozen features reach test AUC {E['mean']['auc']:.3f} / {E['attn']['auc']:.3f} / {E['cata']['auc']:.3f} (mean / attn / cata): tied.")
R_ = RESULTS["paper1_rlvs"]["data"]
print("On RLVS (an easier set) test accuracy is " + ", ".join(f"{k} {R_[k]['test']['accuracy']:.3f}" for k in R_) + " (paper 1 reports 97%).")
print(f"Fine-tuned VideoMAE reaches test AUC {S['videomae_finetuned']['auc']:.3f} and F1 {S['videomae_finetuned']['f1']:.3f}, far above CATA. Its validation AUC was the same, so it is not a validation-selection effect.")
print("Possible cause, NOT yet checked: near-duplicate clips shared by RWF train and test, which a split by source group cannot catch. VideoMAE therefore stays a benchmark, not a claim.")
''')

md("""
## 7. Suspicious activity, falls and posture: analysis
""")

code('''
print(f"Suspicious vs normal (UCF-Crime test, {n_abn} abnormal / {n_nor} normal videos): AUC {U['suspicious_auc']:.3f}, precision {prec:.3f}, recall {rec:.3f}.")
print(f"Naming the crime type is weak: six-class macro F1 {U['six_class_macro_f1']:.3f} (only 3 Assault, 5 Fighting, 5 Robbery test videos), so the system says 'suspicious' and does not rely on the label.")
cl, ru = C["classifier"], C["rule"]
print(f"Fall classifier vs rule on CAUCAFall: F1 {cl['f1']:.3f} vs {ru['f1']:.3f}; precision {cl['precision']:.3f} vs {ru['precision']:.3f}; recall {cl['recall']:.3f} vs {ru['recall']:.3f}. The classifier trades some recall for far fewer false alarms (look-alikes: kneel, sit down, pick up an object).")
print(f"Posture rules on held-out subjects: fall F1 {P['fall']['f1']:.3f}; crouch F1 {P['crouch']['utd']['f1']:.3f}. Lying down, hands over face and raising hands have not been evaluated on their own.")
em = RESULTS["emotion_fer"]["data"]; uv = RESULTS["ucf_video_level"]["data"]
print(f"Emotion CNN on FER-2013 test: accuracy {em['test_accuracy']:.3f}, macro F1 {em['test_macro_f1']:.3f}. Not used in alerts.")
print(f"Video-level UCF comparison model: accuracy {uv['test_accuracy']:.3f}, macro F1 {uv['test_macro_f1']:.3f}, anomaly-vs-normal AUC {uv['anomaly_vs_normal_auc']:.3f}.")
''')

md("""
## 8. Operating point: how many false alarms are we willing to accept?
Each module's alert threshold is set so it fires on at most a chosen share (the budget) of normal tuning clips.
A looser budget catches more events and raises more false alarms. Recall for violence is on RWF validation, fall is leave-one-subject-out, suspicious is UCF validation.
""")

code('''
B = pd.DataFrame([{"Budget": f"{r['budget']:.0%}",
                   "Violence recall": r["violence"]["recall"], "Violence false alarms": r["violence"]["false_alarm_rate"],
                   "Fall recall": r["fall"]["recall"], "Fall false alarms": r["fall"]["false_alarm_rate"],
                   "Suspicious recall": r["suspicious"]["recall"], "Suspicious false alarms": r["suspicious"]["false_alarm_rate"]}
                  for r in RESULTS["budget_sweep"]["data"]]).set_index("Budget")
display(B)
fig, ax = plt.subplots(figsize=(6.5, 4))
for mod, col in (("Violence", "#d62728"), ("Fall", "#1f77b4"), ("Suspicious", "#2ca02c")):
    ax.plot(B[f"{mod} false alarms"], B[f"{mod} recall"], "o-", color=col, label=mod)
ax.set_xlabel("false-alarm rate"); ax.set_ylabel("recall"); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend()
ax.set_title("Recall bought per false alarm (budgets 5, 10, 15, 20%)"); plt.tight_layout(); plt.show()
M = RESULTS["meva_replay"]["data"]
print("Real school-camera footage (MEVA, 0.67 h, not tuned on): " + "; ".join(f"{float(b):.0%} budget -> {m['alerts']} alerts ({m['alerts_per_hour']:.1f}/h)" for b, m in M.items()))
print("Live setting: 10% budget. The final test above was run at the strict 5% setting; the 10% setting was chosen on validation and tuning clips and is not covered by it.")
''')

md("""
## 9. Are the explanations faithful?
Deletion test on 120 validation fight clips: if the highlighted evidence really drives the score, removing it should hurt the score far more than removing random evidence.
""")

code('''
Fa = RESULTS["faithfulness"]["data"]
t = pd.DataFrame({"Evidence removed": ["Top-3 attention frames", "Top-20% Grad-CAM area"],
                  "Score drop (logit)": [Fa["frames_top3_attention"]["top_drop"], Fa["region_top20_gradcam"]["top_drop"]],
                  "Random removal": [Fa["frames_top3_attention"]["random_drop"], Fa["region_top20_gradcam"]["random_drop"]],
                  "Difference": [Fa["frames_top3_attention"]["difference"], Fa["region_top20_gradcam"]["difference"]],
                  "95% CI": [f"{Fa['frames_top3_attention']['ci_low']:.2f} to {Fa['frames_top3_attention']['ci_high']:.2f}",
                             f"{Fa['region_top20_gradcam']['ci_low']:.2f} to {Fa['region_top20_gradcam']['ci_high']:.2f}"]})
display(t)
fps = RESULTS["speed"]["data"]
print(f"Speed on a MacBook Air M4 with every module on, 720p: {min(fps):.1f} to {max(fps):.1f} frames per second (not real time).")
print("This shows the highlights matter to the model; it does not show they are causes in the scene. In crowds the violence heatmap does not localise the fighters.")
''')

md("""
## 10. Findings and honest limits
1. **Violence.** On the held-out RWF-2000 test the live CATA model reaches AUC about 0.87 and F1 about 0.74 at 0.5. That is below the roughly 94% published for RWF-2000 and below paper 1's 97% on RLVS. Only paper 1's abstract was available, so CATA is our interpretation.
2. **CATA's edge did not hold on test.** It led on validation but ties the fine-tuned model on test; the variants are not clearly separated.
3. **VideoMAE benchmark is far higher (AUC 0.99).** Not claimed until the near-duplicate check is done.
4. **Whole system.** At strict settings the system catches about two thirds of fights with about 18% false alarms on non-fights; the violence module alone is precise (0.895) but misses fights (recall 0.555).
5. **Suspicious activity** separates suspicious from normal moderately (AUC 0.83) but cannot name the crime reliably.
6. **Falls and posture** use staged data with few subjects; nothing is tested on real incidents.
7. **Trade-off.** Every gain in recall costs false alarms (section 8). We chose a budget by a rule fixed beforehand, and report both ends.

**Not done yet:** near-duplicate check for RWF; gender detection (deferred); separate evaluation of the lying / hands-over-face / raising-hands rules.
""")


class Runner:
    def __init__(self) -> None:
        self.ns: dict = {}
        self.out: list = []

        def display(obj) -> None:
            if hasattr(obj, "to_html"):
                self.out.append(nbf.v4.new_output("display_data", data={"text/html": obj.to_html(float_format=lambda x: f"{x:.3f}"),
                                                                       "text/plain": repr(obj)}))
            else:
                self.out.append(nbf.v4.new_output("display_data", data={"text/plain": repr(obj)}))

        def show() -> None:
            for num in plt.get_fignums():
                buf = io.BytesIO()
                plt.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight")
                self.out.append(nbf.v4.new_output("display_data", data={"image/png": base64.b64encode(buf.getvalue()).decode()}))
            plt.close("all")

        self.ns["display"] = display
        plt.show = show

    def run(self, src: str, count: int) -> list:
        self.out = []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(src, self.ns)
        outputs = []
        if buf.getvalue():
            outputs.append(nbf.v4.new_output("stream", name="stdout", text=buf.getvalue()))
        return outputs + self.out


def main() -> None:
    data = json.dumps(results(), indent=1)
    assert '"""' not in data
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    runner, n = Runner(), 0
    for kind, src in cells:
        if kind == MD:
            nb.cells.append(nbf.v4.new_markdown_cell(src))
            continue
        n += 1
        src_template = src
        src = src.replace("@@DATA@@", data)
        cell = nbf.v4.new_code_cell(src)
        cell.execution_count = n
        if "@@DATA@@" in src_template:
            cell.metadata["jupyter"] = {"source_hidden": True}
        cell.outputs = runner.run(src, n)
        nb.cells.append(cell)
    out = Path("notebooks/UniGuard_quantitative_analysis.ipynb")
    nbf.write(nb, out)
    nbf.validate(nb)
    print(out, len(nb.cells), "cells")


if __name__ == "__main__":
    main()

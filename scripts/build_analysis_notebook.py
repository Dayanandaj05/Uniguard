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
        "violence_rwf_test": {"source": "outputs/results/final_rwf_test.json, scorers block (each model scored once on the 400 test clips)",
                              "data": {k: final["scorers"][k] for k in ("baseline", "finetuned", "cata", "videomae_finetuned")}},
        "paper1_rwf_val": {"source": "cache/kaggle_runs/cata-rwf/out/cata_rwf.json", "data": {k: v["val"] for k, v in rwf.items()}},
        "paper1_rlvs": {"source": "cache/kaggle_runs/cata-rlvs2/out/cata_rlvs.json", "data": {k: v for k, v in
                        {n: {"val": r["val"], "test": r["test"]} for n, r in rlvs.items()}.items()}},
        "suspicious_ucf": {"source": "outputs/results/e4_person_crime.json", "data": js(R / "e4_person_crime.json")},
        "fall_caucafall": {"source": "outputs/results/fall_heldout_cauca.json", "data": js(R / "fall_heldout_cauca.json")},
        "emotion_fer": {"source": "outputs/results/emotion_fer2013.json", "data": {k: js(R / "emotion_fer2013.json")[k] for k in ("test_accuracy", "test_macro_f1", "n_test")}},
        "duplicate_check": {"source": "outputs/results/rwf_duplicate_check.json (flagged list omitted) and rwf_clean_subset.json",
                            "data": {"check": {k: v for k, v in js(R / "rwf_duplicate_check.json").items() if k != "flagged"},
                                     "clean": js(R / "rwf_clean_subset.json")}},
        "videomae_confirm": {"source": "outputs/results/violence_confirm.json", "data": js(R / "violence_confirm.json")},
        "faithfulness": {"source": "outputs/results/faithfulness.json", "data": js(R / "faithfulness.json")},
    }


MD, CODE = "md", "code"
cells: list[tuple[str, str]] = []


def md(t: str) -> None:
    cells.append((MD, t.strip("\n")))


def code(t: str) -> None:
    cells.append((CODE, t.strip("\n")))


md("""
# UniGuard: trained models, quantitative analysis
**A unified, explainable surveillance framework built from three PSG Tech papers**
(violence detection, distress detection, suspicious-activity recognition). Daya, MCA, PSG College of Technology. December 2026.

This notebook covers the **models we trained** only: what each one does, what it was trained and tested on, and its precision, recall and F1.
Whole-system alert testing is not part of it.

**Metrics.** **Precision**: of the clips the model flagged, the share that were right. **Recall**: of the real events, the share it caught.
**F1**: the balance of the two (harmonic mean). **AUC**: how well the model ranks events above non-events, whatever the threshold.
**Validation** figures were used to choose epochs and thresholds, so they are optimistic. **Test** figures are on held-out data, scored once.
Every number is loaded from a result file written by a script (the data cell lists each source).
""")

md("""
## 1. The planned pipeline
""")

code(r'''
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(13, 6.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
def box(x, y, w, h, title, sub, fc, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec="#333",
                                lw=1.2, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h * .64, title, ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(x + w / 2, y + h * .27, sub, ha="center", va="center", fontsize=7.6, color="#222")
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color="#333", lw=1.3))

box(0.15, 2.45, 1.7, 1.3, "Video", "camera or file\n5 s windows", "#eeeeee")
box(2.35, 2.45, 2.3, 1.3, "People tracking", "YOLOv8-pose + DeepSORT\nboxes, 17 body points, IDs", "#dbe9f6")
box(5.4, 4.55, 3.0, 1.3, "Violence  (paper 1)", "CATA: MobileNetV2 + BiLSTM\n+ temporal attention", "#f9d9d9")
box(5.4, 2.45, 3.0, 1.3, "Distress  (paper 2)", "posture rules + fall classifier\n(emotion left out)", "#fdebc8")
box(5.4, 0.35, 3.0, 1.3, "Suspicious activity  (paper 3)", "per-person CNN-LSTM (MIL)\non UCF-Crime", "#dcf0d8")
box(9.15, 2.45, 1.85, 1.3, "Alert logic", "Normal / Potential /\nCritical; persistence", "#e6dff2")
box(11.35, 3.75, 1.6, 1.75, "Evidence", "tagged clip,\nsuspect image,\nGrad-CAM", "#e6dff2")
box(11.35, 0.7, 1.6, 1.75, "Notify", "Telegram\ndashboard", "#e6dff2")
box(2.35, 0.35, 2.3, 1.0, "Gender (later)", "only if feasible", "#ffffff", dashed=True)
arrow(1.85, 3.1, 2.35, 3.1)
for yy in (5.2, 3.1, 1.0):
    arrow(4.65, 3.1, 5.4, yy)
for yy in (5.2, 3.1, 1.0):
    arrow(8.4, yy, 9.15, 3.1)
arrow(11.0, 3.1, 11.35, 4.5); arrow(11.0, 3.1, 11.35, 1.6)
arrow(3.5, 1.35, 3.5, 2.45)
ax.text(6.5, 6.05, "All three modules share one tracker, so every alert can name the person involved", ha="center", fontsize=9, color="#444")
plt.tight_layout(); plt.show()
''')

code('''
import json, math
import numpy as np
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
| **RWF-2000** | 2,000 real surveillance clips, fight vs non-fight | Main violence set. 1,344 train / 256 validation (split by source group) / 400 test (official val folder, scored once) |
| **RLVS** | 2,000 real-life violence / non-violence clips | Second violence set to check paper 1's claim (own 70/15/15 split: 1,400 / 300 / 300) |
| **UCF-Crime (subset)** | Surveillance videos of crimes and normal footage, labelled per video | Trains and tests the per-person suspicious-activity model (410 / 111 / 197 videos) |
| **UR Fall, GMDCSA24** | Staged falls and daily activities | Train the fall classifier (leave-one-subject-out validation) |
| **CAUCAFall** | Staged falls plus look-alikes (kneel, sit, pick up an object) | Held-out test of the fall classifier |
| **FER-2013** | About 36,000 face images, 7 emotions | Emotion model from paper 2 (trained, left out of the pipeline for now) |
""")

md("""
## 3. The trained models: what each does and how
**Violence (paper 1)**
- **BiLSTM heads (mean / attention / CATA).** A frozen ImageNet MobileNetV2 turns each of 16 frames into 1,280 numbers; a bidirectional LSTM reads the sequence both ways; the head then pools it by plain average (*mean*), by learned attention (*attn*), or by attention plus a motion-energy signal (*CATA*, our reading of paper 1's abstract). Trained on RWF-2000, 3 seeds each.
- **Paper-1 reproduction: baseline, fine-tuned, CATA.** MobileNetV2 + BiLSTM trained end to end; the fine-tuned versions also update the image backbone. *Baseline* averages over time; *CATA* adds context-aware temporal attention, so the model learns which frames and how much motion matter. Trained on RWF-2000 and, separately, RLVS.
- **VideoMAE fine-tuned.** A large video transformer (pretrained on Kinetics) fine-tuned on our RWF-2000 split. A benchmark for comparison, not part of the pipeline.

**Suspicious activity (paper 3)**
- **Per-person CNN-LSTM.** Crops each tracked person, extracts features per frame, and an LSTM scores the sequence. UCF-Crime labels exist only per video, so it uses multiple-instance learning: it learns which person-clips most likely carry the crime. Grad-CAM shows where it looked.

**Distress (paper 2)**
- **Fall classifier (random forest).** Judges a fall from pose features such as torso angle, drop speed and body aspect ratio, computed from the tracker's body points.
- **Emotion CNN (MobileNetV2).** Classifies facial emotion on FER-2013. Trained, but not in the pipeline because it did not separate distress on our clips.
""")

code('''
rows = []
def add(model, dataset, split, n, m, note=""):
    rows.append({"Model": model, "Dataset": dataset, "Evaluated on": split, "n": n,
                 "Precision": m.get("precision"), "Recall": m.get("recall"), "F1": m.get("f1"),
                 "Accuracy": m.get("accuracy"), "AUC": m.get("auc"), "Note": note})

E = RESULTS["e1_bilstm_rwf_test"]["data"]
for v in ("mean", "attn", "cata"):
    add(f"BiLSTM head: {v}", "RWF-2000", "test (400)", 400, E[v], "mean of 3 seeds, max-F1 threshold from validation")

S = RESULTS["violence_rwf_test"]["data"]
for key, name in (("baseline", "Paper-1 baseline"), ("finetuned", "Paper-1 fine-tuned"), ("cata", "Paper-1 CATA"),
                  ("videomae_finetuned", "VideoMAE fine-tuned (benchmark)")):
    add(name, "RWF-2000", "test (400)", 400, S[key], "threshold " + ("0.306 (from validation)" if key == "videomae_finetuned" else "0.5"))

RL = RESULTS["paper1_rlvs"]["data"]
for key, name in (("baseline", "Paper-1 baseline"), ("finetuned", "Paper-1 fine-tuned"), ("cata", "Paper-1 CATA")):
    add(name, "RLVS", "test (300)", 300, RL[key]["test"], "threshold 0.5")

U = RESULTS["suspicious_ucf"]["data"]["test"]
n_abn = sum(v for k, v in U["n"].items() if k != "Normal"); n_nor = U["n"]["Normal"]
tp = round(U["recall_at_threshold"] * n_abn); fp = round(U["false_alarm_rate"] * n_nor)
prec = tp / (tp + fp); rec = tp / n_abn
add("Per-person CNN-LSTM (suspicious vs normal)", "UCF-Crime", f"test ({n_abn + n_nor} videos)", n_abn + n_nor,
    {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec), "auc": U["suspicious_auc"]},
    "precision and F1 derived from recall, false-alarm rate and class counts")

C = RESULTS["fall_caucafall"]["data"]
add("Fall classifier (random forest)", "CAUCAFall", "held out (100)", 100, C["classifier"])
em = RESULTS["emotion_fer"]["data"]
add("Emotion CNN (7 classes)", "FER-2013", f"test ({em['n_test']})", em["n_test"], {"accuracy": em["test_accuracy"], "f1": em["test_macro_f1"]},
    "F1 is macro-averaged over 7 classes; precision and recall not stored")

master = pd.DataFrame(rows)
pd.options.display.float_format = "{:.3f}".format
display(master.drop(columns=["Note"]))
''')

md("""
## 4. Precision, recall and F1 on held-out data
""")

code('''
PAL = {"Precision": "#1f77b4", "Recall": "#d62728", "F1": "#2ca02c"}
def bars(df, title):
    df = df.set_index("Model")[["Precision", "Recall", "F1"]]
    ax = df.plot.bar(figsize=(11, 4.6), color=[PAL[c] for c in df.columns], width=0.8)
    ax.set_ylim(0, 1.2); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.set_ylabel("score"); ax.set_title(title)
    ax.grid(axis="y", alpha=.3); ax.legend(loc="upper center", ncol=3)
    plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.show()

bars(master[(master["Dataset"] == "RWF-2000") & master["Model"].str.contains("BiLSTM")], "Violence: BiLSTM heads on RWF-2000 test (mean of 3 seeds)")
''')

code('''
bars(master[(master["Dataset"] == "RWF-2000") & ~master["Model"].str.contains("BiLSTM")], "Violence: paper-1 variants and VideoMAE on RWF-2000 test")
''')

code('''
bars(master[master["Dataset"] == "RLVS"], "Violence: paper-1 variants on RLVS test")
''')

code('''
bars(master[master["Model"].str.contains("Per-person|Fall")], "Suspicious activity and fall models on their held-out sets")
''')

md("""
## 5. Confusion matrices (rows = truth, columns = prediction)
""")

code('''
cms = [("Paper-1 baseline (RWF test)", S["baseline"]["confusion_matrix"], ["no fight", "fight"]),
       ("Paper-1 CATA (RWF test)", S["cata"]["confusion_matrix"], ["no fight", "fight"]),
       ("VideoMAE fine-tuned (RWF test)", S["videomae_finetuned"]["confusion_matrix"], ["no fight", "fight"]),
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
## 6. Violence models: analysis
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
print("On RLVS (an easier set) test accuracy is " + ", ".join(f"{k} {RL[k]['test']['accuracy']:.3f}" for k in RL) + " (paper 1 reports 97%).")
print(f"Fine-tuned VideoMAE reaches test AUC {S['videomae_finetuned']['auc']:.3f} and F1 {S['videomae_finetuned']['f1']:.3f}, far above the CATA model. Its validation AUC was the same, so this is not a validation-selection effect.")
D = RESULTS["duplicate_check"]["data"]
dc, cl = D["check"], D["clean"]["auc"]
print(f"Leak check: {dc['test_with_near_duplicate']} of {dc['n_test']} test clips ({dc['test_fraction']:.2%}) have a near-duplicate in the training folder (train-vs-train baseline {dc['baseline_train_other_group_fraction']:.2%}); rule: more than 5% would count as a leak.")
print("With those clips removed, AUC: " + ", ".join(f"{k} {v['all']:.3f} -> {v['clean']:.3f}" for k, v in cl.items()) + ". VideoMAE's lead is real; it stays a benchmark because the project reproduces paper 1.")
Cf = RESULTS["videomae_confirm"]["data"]
print(f"VideoMAE as a confirmation of CATA alerts (rule fixed beforehand): false alarms RWF val {Cf['cata_alone']['rwf_val']['false_alarm_rate']:.1%} -> {Cf['cata_plus_videomae']['rwf_val']['false_alarm_rate']:.1%}, RLVS test {Cf['cata_alone']['rlvs_test']['false_alarm_rate']:.1%} -> {Cf['cata_plus_videomae']['rlvs_test']['false_alarm_rate']:.1%}; RLVS recall {Cf['cata_alone']['rlvs_test']['recall']:.1%} -> {Cf['cata_plus_videomae']['rlvs_test']['recall']:.1%}. Decision: {Cf['decision']} (recall loss above the 5-point limit).")
''')

md("""
## 7. Suspicious activity, falls and emotion: analysis
""")

code('''
print(f"Suspicious vs normal (UCF-Crime test, {n_abn} abnormal / {n_nor} normal videos): AUC {U['suspicious_auc']:.3f}, precision {prec:.3f}, recall {rec:.3f}.")
print(f"Naming the crime type is weak: six-class macro F1 {U['six_class_macro_f1']:.3f} (only 3 Assault, 5 Fighting, 5 Robbery test videos), so the model is used to say 'suspicious', not to name the crime.")
cl = C["classifier"]
print(f"Fall classifier on CAUCAFall (held-out people, 50 falls and 50 look-alikes): precision {cl['precision']:.3f}, recall {cl['recall']:.3f}, F1 {cl['f1']:.3f}, AUC {cl['auc']:.3f}. Its false alarms are look-alike movements: " + ", ".join(sorted(set(cl["false_positives_by_activity"]))) + ".")
print(f"Emotion CNN on FER-2013 test: accuracy {em['test_accuracy']:.3f}, macro F1 {em['test_macro_f1']:.3f}. Typical for this dataset, but not useful for distress on our clips, so it is left out of the pipeline.")
''')

md("""
## 8. Do the explanations reflect what the model uses?
Deletion test on 120 validation fight clips for the CATA model: if the highlighted evidence really drives the score, removing it should hurt the score far more than removing random evidence.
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
print("The highlights matter to the model; this does not show they are causes in the scene. In crowds the violence heatmap does not localise the fighters.")
''')

md("""
## 9. Findings and honest limits
1. **Violence.** The paper-1 models reach AUC about 0.87 and F1 about 0.74 on the held-out RWF-2000 test. That is below the roughly 94% published for RWF-2000, and below paper 1's 97% on RLVS (we reach 0.957 to 0.977 on our own RLVS split). Only paper 1's abstract was available, so CATA is our interpretation.
2. **CATA's edge did not hold on test.** It led on validation but ties the fine-tuned model on test; the variants are not clearly separated. The BiLSTM heads on frozen features are tied with each other at lower AUC.
3. **The VideoMAE benchmark scores far higher (AUC 0.99), and it is not a leak.** Only 2.25% of test clips have a near-duplicate in train, and its AUC is unchanged without them. It is kept as a benchmark and as an optional confirmation of CATA alerts (not adopted: it cost 6.7 points of recall on RLVS, limit 5).
4. **Suspicious activity** separates suspicious from normal moderately (AUC 0.83) but cannot name the crime reliably.
5. **Falls** are detected well on held-out staged people (F1 0.81) but the data is staged, with few subjects; nothing is tested on real incidents.
6. **Emotion** reaches 0.67 accuracy on FER-2013 and is left out of the pipeline.

**Left out:** gender detection (skipped on ethical and accuracy grounds). Emotion is trained but not used in alerts.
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

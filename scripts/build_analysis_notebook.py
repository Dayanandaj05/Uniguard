"""Build and execute notebooks/UniGuard_quantitative_analysis.ipynb: metrics for every model used in UniGuard.

    python scripts/build_analysis_notebook.py            # build + execute (outputs saved in the notebook)
    python scripts/build_analysis_notebook.py --no-run   # build only

Every number in the notebook is read from a result file written by a script (JSON with a data_source field, or saved
per-clip scores). Where per-clip scores exist, accuracy / precision / recall / F1 / specificity / AUC are recomputed from
them; otherwise they are recomputed from the saved confusion matrix, or shown as stored. Nothing is typed in by hand.
The RWF-2000 test set is not re-read: test rows come from the summary files of the two logged test reads.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "UniGuard_quantitative_analysis.ipynb"

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("md", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# UniGuard: quantitative analysis of every model
**Unified, explainable detection of violence, distress and suspicious activity in surveillance video**
(built from three PSG Tech papers: P1 CATA MobileNetV2-LSTM violence, P2 multi-modal distress, P3 explainable suspicious activity).

How to read this notebook
- Every number is loaded from a result file in `outputs/` or `cache/` that a script wrote; the source is printed under each table.
- **Accuracy, precision, recall, F1, specificity, false-alarm rate** are computed at a stated threshold; **AUC** is threshold-free.
- *Validation* = our split carved from the RWF train folder (256 clips) or each dataset's own validation part: used for choosing
  thresholds and models, so slightly optimistic. *Test* = held-out data used only to report. The RWF-2000 test set (official `val`
  folder, 400 clips) was read twice, both logged: the frozen system (18 Dec) and the CATA + CLIP ensemble (E13, 20 Dec).
- Positive class = the abnormal event (fight, fall, suspicious). False-alarm rate = 1 - specificity.
""")

code(r'''
import glob, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
warnings.filterwarnings("ignore")
ROOT = Path.cwd() if (Path.cwd() / "src").is_dir() else Path.cwd().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from budget_sweep import threshold_for            # the same budget threshold the system uses
from src.experts.violence_ensemble import ensemble  # mean-of-logits ensemble used by the optional modes
pd.set_option("display.precision", 3); pd.set_option("display.max_colwidth", 70)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

def latest(pattern):
    hits = sorted(glob.glob(str(ROOT / pattern)))
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[-1])

def load(pattern):
    return json.loads(latest(pattern).read_text())

def rel(pattern):
    return str(latest(pattern).relative_to(ROOT))

def from_cm(cm):
    """Metrics from a 2x2 confusion matrix [[TN, FP], [FN, TP]] (rows = truth, columns = prediction)."""
    (tn, fp), (fn, tp) = np.asarray(cm, dtype=float)
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"Accuracy": (tp + tn) / (tn + fp + fn + tp), "Precision": p, "Recall": r,
            "F1": 2 * p * r / (p + r) if p + r else 0.0, "Specificity": spec, "False alarms": 1 - spec,
            "Balanced acc": (r + spec) / 2, "n": int(tn + fp + fn + tp)}

def cm_from(y, s, t):
    pred = np.asarray(s) >= t; y = np.asarray(y).astype(bool)
    return [[int((~y & ~pred).sum()), int((~y & pred).sum())], [int((y & ~pred).sum()), int((y & pred).sum())]]

def from_scores(y, s, t):
    return from_cm(cm_from(y, s, t)) | {"AUC": roc_auc_score(y, s), "Threshold": t}

def from_rates(recall, fa, n_pos, n_neg):
    """Confusion matrix rebuilt exactly from recall and false-alarm rate (both are counts over known class sizes)."""
    tp, fp = round(recall * n_pos), round(fa * n_neg)
    return [[n_neg - fp, fp], [n_pos - tp, tp]]

COLS = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "False alarms", "AUC", "Threshold", "n"]
def table(rows):
    df = pd.DataFrame(rows).set_index("Model")
    return df[[c for c in COLS + ["Source"] if c in df.columns]]

def plot_cms(items, ncols=4, labels=("normal", "event")):
    n = len(items); rows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(rows, ncols, figsize=(3.3 * ncols, 3.0 * rows)); axes = np.atleast_1d(axes).ravel()
    for ax, (title, cm) in zip(axes, items):
        cm = np.asarray(cm); ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], [f"pred {labels[0]}", f"pred {labels[1]}"], fontsize=8)
        ax.set_yticks([0, 1], [f"true {labels[0]}", f"true {labels[1]}"], fontsize=8); ax.set_title(title, fontsize=9)
    for ax in axes[n:]:
        ax.axis("off")
    plt.tight_layout(); plt.show()

def bars(df, title, metrics=("Precision", "Recall", "F1")):
    ax = df[list(metrics)].plot.barh(figsize=(9, 0.45 * len(df) + 1.2), width=0.8,
                                      color=["#1f77b4", "#d62728", "#2ca02c", "#9467bd"][:len(metrics)])
    ax.set_xlim(0, 1); ax.set_title(title, fontsize=10); ax.invert_yaxis(); ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); plt.show()
print("repo:", ROOT)
''')

md("""
## 1. The models at a glance
| Module | Model | Status in the app |
|---|---|---|
| Front-end | YOLOv8n-pose + DeepSORT (people, 17 keypoints, IDs) | live, shared by all modules |
| Violence (P1) | BiLSTM heads on frozen MobileNetV2 (mean / attention / CATA) | first-phase models, superseded |
| Violence (P1) | Paper-1 baseline / fine-tuned / **CATA** MobileNetV2-BiLSTM | **CATA = live default** |
| Violence | Pretrained VideoMAE (lmazzon70), fine-tuned VideoMAE | benchmark; optional `--high-accuracy` |
| Violence | Frozen CLIP / DINOv2 features + CATA head (E5, E9) | experiments |
| Violence | CATA + frozen CLIP ensemble (E11-E13) | optional, superseded |
| Violence | **Fine-tuned CLIP ViT-B/16 + CATA head** (E14, E15b) | **optional accurate mode** |
| Violence | Fine-tuned DINOv2 + CATA head (E14, E15); distilled CATA | experiments |
| Distress (P2) | Pose rules (fall, crouch, hands over face, aggressive motion) | posture cues live |
| Distress (P2) | Fall classifier (random forest on pose features); yolov8m variant (E10) | live; optional `--accurate-falls` |
| Distress (P2) | Emotion CNN (FER-2013) | trained, not used in alerts |
| Suspicious (P3) | Per-person CNN-LSTM (UCF-Crime), scene-level UCF model | live / analysis |
| System | Alert state machine, fusion variants, whole pipeline | live |
""")

# ---------------------------------------------------------------- violence: RWF test
md("""
## 2. Violence on the RWF-2000 test set (400 clips, held out)
Thresholds were fixed on validation before each read. Paper-1 models at 0.5 and at the deployed alert threshold;
the CATA + CLIP ensemble and CATA at both alert settings come from the second, logged test read (E13).
""")
code(r'''
F = load("outputs/results/final_rwf_test.json"); E13 = load("outputs/experiments/*_e13_second_test/summary.json")
E1 = load("outputs/results/e1_test_summary.json"); E2 = load("outputs/results/e2_videomae_summary.json")
src_f, src_13 = rel("outputs/results/final_rwf_test.json"), rel("outputs/experiments/*_e13_second_test/summary.json")
rows, cms = [], []
for key, name in [("baseline", "P1 baseline MobileNetV2-LSTM @0.5"), ("finetuned", "P1 fine-tuned MobileNetV2-LSTM @0.5"),
                  ("cata", "P1 CATA @0.5"),
                  ("videomae_finetuned", "VideoMAE fine-tuned on our train split")]:
    s = F["scorers"][key]; m = from_cm(s["confusion_matrix"])
    assert abs(m["Recall"] - s["recall"]) < 1e-9 and abs(m["Accuracy"] - s["accuracy"]) < 1e-9  # orientation check
    rows.append({"Model": name, **m, "AUC": s["auc"], "Threshold": s["threshold"], "Source": src_f}); cms.append((name, s["confusion_matrix"]))
for setting in ("standard", "strict"):
    for key, name in [("cata", "CATA"), ("ensemble", "CATA + frozen CLIP ensemble")]:
        s = E13[key][setting]; auc = E13["auc"]["cata" if key == "cata" else "ens"]["auc"]
        rows.append({"Model": f"{name} @{setting} alert setting", **from_cm(s["confusion_matrix"]), "AUC": auc,
                     "Threshold": s["threshold"], "Source": src_13})
        cms.append((f"{name} ({setting})", s["confusion_matrix"]))
s = E2["test"]["maxF1"]
rows.append({"Model": "VideoMAE pretrained (lmazzon70) @val max-F1", **from_cm(s["confusion_matrix"]), "AUC": s["auc"],
             "Threshold": s["threshold"], "Source": "outputs/results/e2_videomae_summary.json"})
cms.append(("VideoMAE pretrained", s["confusion_matrix"]))
for v in ("mean", "attn", "cata"):
    e = E1["ensemble_ci"][v]
    rows.append({"Model": f"BiLSTM-{v} on frozen MobileNetV2 (3 seeds)", "Accuracy": e["acc"], "AUC": e["auc"], "n": E1["n_test"],
                 "Source": "outputs/results/e1_test_summary.json (accuracy and AUC only)"})
rwf_test = table(rows); rwf_test
''')
code(r'''
bars(rwf_test.dropna(subset=["F1"]), "Violence on RWF-2000 test: precision, recall, F1")
plot_cms(cms, labels=("no fight", "fight"))
print("AUC with 95% bootstrap CI (E13):", {k: (round(v["auc"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in E13["auc"].items()})
''')

# ---------------------------------------------------------------- violence: validation, per-clip
md("""
## 3. Violence on our validation split (256 clips), recomputed from per-clip scores
The fine-tuned CLIP model has **no RWF test number** (the test set was not read a third time), so its RWF evidence is here
and on RLVS (section 4). Two operating points per model: 0.5, and the threshold that flags 10% of validation non-fights
(the "standard" false-alarm budget, chosen on these same clips, so in-sample).
""")
code(r'''
live = np.load(ROOT / "cache/kaggle_runs/cata-thresholds/out/cata_val_scores.npz"); y = live["labels"]
e9 = np.load(latest("outputs/experiments/*_e9_clip_cata/val_scores.npz")); assert (e9["labels"] == y).all()
def seeds(run, prefix):
    v = [np.load(f) for f in sorted((ROOT / run).glob(f"{prefix}_s*_val.npz"))]
    assert all((x["labels"] == y).all() for x in v); return np.mean([x["scores"] for x in v], 0)
val_scores = {"P1 CATA (live default)": live["scores"],
              "Frozen CLIP + CATA head (E9)": e9["ensemble"],
              "CATA + frozen CLIP ensemble (E11)": ensemble(live["scores"], e9["ensemble"]),
              "Fine-tuned DINOv2 + CATA head (E14/E15)": seeds("cache/kaggle_runs/e14-ft-dinov2/out", "dinov2_base_b2"),
              "Fine-tuned CLIP + CATA head (E14/E15b)": seeds("cache/kaggle_runs/e14-ft-clip/out", "clip_b16_b2")}
rows = []
for name, s in val_scores.items():
    rows.append({"Model": name + " @0.5", **from_scores(y, s, 0.5)})
    rows.append({"Model": name + " @10% budget", **from_scores(y, s, threshold_for(s[y == 0], 0.10))})
val_tab = table(rows); val_tab["Source"] = "per-clip validation scores (cache/kaggle_runs, outputs/experiments/*_e9)"
print(f"{len(y)} clips: {int(y.sum())} fights, {int((y == 0).sum())} non-fights"); val_tab
''')
code(r'''
fig, ax = plt.subplots(figsize=(6.2, 5))
for name, s in val_scores.items():
    fpr, tpr, _ = roc_curve(y, s); ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
ax.axvline(0.10, ls="--", c="gray", lw=0.8); ax.text(0.11, 0.05, "10% false-alarm budget", fontsize=8, color="gray")
ax.plot([0, 1], [0, 1], c="lightgray", lw=0.8); ax.set_xlabel("false-alarm rate"); ax.set_ylabel("recall")
ax.set_title("Violence ROC on our RWF validation split", fontsize=10); ax.legend(fontsize=7, loc="lower right"); plt.show()
bars(val_tab[val_tab.index.str.endswith("budget")], "Violence on RWF validation at the 10% false-alarm budget")
''')
md("""
Other violence models measured on the same validation split (summary values; per-clip scores not kept):
""")
code(r'''
P1 = load("cache/kaggle_runs/cata-rwf/out/cata_rwf.json")["results"]; E5 = load("outputs/experiments/*_e5_backbones/summary.json")
FT = load("outputs/results/finetune_history.json"); D = load("outputs/results/cata_distill.json")
rows = [{"Model": f"P1 {k} (one seed, epoch picked on val) @0.5", "Accuracy": v["val"]["accuracy"], "Precision": v["val"]["precision"],
         "Recall": v["val"]["recall"], "F1": v["val"]["f1"], "AUC": v["val"]["auc"], "Source": "cache/kaggle_runs/cata-rwf/out/cata_rwf.json"}
        for k, v in P1.items()]
E1v = load("outputs/results/e1_test_summary.json")["val_auc_mean"]
rows += [{"Model": f"BiLSTM-{k} on frozen MobileNetV2 (mean of 3 seeds)", "AUC": v, "Source": "outputs/results/e1_test_summary.json"} for k, v in E1v.items()]
def find_aucs(d, path=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from find_aucs(v, f"{path}{k} / ")
        elif k in ("mean_val_auc", "val_auc_mean", "mean_auc") and isinstance(v, (int, float)):
            yield path.rstrip(" / "), v
rows += [{"Model": "E5 frozen " + name.replace("runs / ", "").replace("/", " features, ") + " head", "AUC": a, "Source": rel("outputs/experiments/*_e5_backbones/summary.json")}
         for name, a in find_aucs(E5)]
rows += [{"Model": f"CATA distilled from VideoMAE ({k})", "AUC": v["rwf_val_auc"], "Source": "outputs/results/cata_distill.json"}
         for k, v in D["runs"].items()]
other_val = table(rows); other_val
''')
code(r'''
print("Fine-tuned VideoMAE training history (validation, per epoch):")
pd.DataFrame(FT["history"] if "history" in FT else FT).head(10)
''')

# ---------------------------------------------------------------- violence: RLVS
md("""
## 4. Violence on RLVS: a second dataset the RWF models never saw (300 test clips)
Recomputed from per-clip scores. Thresholds were set before the RLVS test was read (from RWF validation, or the higher of
the RWF-validation and RLVS-validation 10% thresholds, as each experiment's rule says). The paper-1 rows at the bottom were
**trained on RLVS** (our 70/15/15 split), the setting of the paper's reported 97%.
""")
code(r'''
cata_t = pd.read_csv(ROOT / "cache/kaggle_runs/confirm-scores/out/rlvs_test.csv")
dino_t = pd.read_csv(ROOT / "cache/kaggle_runs/e15-rlvs-dino/out/rlvs_test_dino.csv").rename(columns={"dino": "dinoft"})
clip_t = pd.read_csv(ROOT / "cache/kaggle_runs/e15b-rlvs-clip/out/rlvs_test_dino.csv").rename(columns={"dino": "clipft"})
R = cata_t.merge(dino_t[["path", "dinoft"]], on="path").merge(clip_t[["path", "clipft"]], on="path"); yr = R.label.values
thr_live = json.loads((ROOT / "configs/cata_thresholds.json").read_text())
E15d, E15c = load("outputs/experiments/*_e15_dinov2_ft/rlvs.json"), load("outputs/experiments/*_e15b_clip_ft/rlvs.json")
E12 = load("outputs/experiments/*_e12_rlvs_ensemble/summary.json")
cata_std = load("outputs/experiments/*_e13_second_test/summary.json")["cata"]["standard"]["threshold"]
vmae_t = load("outputs/results/final_rwf_test.json")["scorers"]["videomae_finetuned"]["threshold"]
rows = [{"Model": "P1 CATA (live) @standard threshold", **from_scores(yr, R.cata, cata_std)},
        {"Model": "Fine-tuned VideoMAE @RWF-val threshold", **from_scores(yr, R.videomae, vmae_t)},
        {"Model": "Fine-tuned DINOv2 + CATA head (E15)", **from_scores(yr, R.dinoft, E15d["threshold"])},
        {"Model": "Fine-tuned CLIP + CATA head (E15b)", **from_scores(yr, R.clipft, E15c["threshold"])}]
for r in rows:
    r["Source"] = "per-clip RLVS test scores (cache/kaggle_runs/{confirm-scores,e15-rlvs-dino,e15b-rlvs-clip})"
n_pos, n_neg = int(yr.sum()), int((yr == 0).sum())
e = E12["ensemble"]["rlvs_test"]
rows.append({"Model": "CATA + frozen CLIP ensemble (E12)", **from_cm(from_rates(e["recall"], e["false_alarm_rate"], n_pos, n_neg)),
             "Threshold": E12["default_threshold"], "Source": rel("outputs/experiments/*_e12_rlvs_ensemble/summary.json")})
for k, v in load("cache/kaggle_runs/cata-rlvs2/out/cata_rlvs.json")["results"].items():
    t = v["test"]; rows.append({"Model": f"P1 {k}, TRAINED on RLVS @0.5", "Accuracy": t["accuracy"], "Precision": t["precision"],
                                "Recall": t["recall"], "F1": t["f1"], "AUC": t["auc"], "n": t["n"],
                                "Source": "cache/kaggle_runs/cata-rlvs2/out/cata_rlvs.json"})
rlvs_tab = table(rows); print(f"RLVS test: {n_pos} fights, {n_neg} non-fights"); rlvs_tab
''')
code(r'''
bars(rlvs_tab.iloc[:5], "Violence on RLVS (unseen dataset): RWF-trained models", ("Precision", "Recall", "F1", "False alarms"))
fig, ax = plt.subplots(figsize=(6, 4.6))
for col, name in [("cata", "P1 CATA"), ("videomae", "Fine-tuned VideoMAE"), ("dinoft", "Fine-tuned DINOv2"), ("clipft", "Fine-tuned CLIP")]:
    fpr, tpr, _ = roc_curve(yr, R[col]); ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(yr, R[col]):.3f})")
ax.set_xlabel("false-alarm rate"); ax.set_ylabel("recall"); ax.set_title("ROC on RLVS test (never trained on)", fontsize=10)
ax.legend(fontsize=8, loc="lower right"); plt.show()
''')

# ---------------------------------------------------------------- distress
md("""
## 5. Distress (paper 2): pose rules, fall classifier, posture cues, emotion
Held-out sets: GMDCSA24 subjects 1 and 4 (69 clips), CAUCAFall (100 clips, never used for tuning), UTD-MHAD and KTH test
subjects. Leave-one-subject-out (LOSO) scores are out-of-fold on the 230 UR Fall + GMDCSA24 clips.
""")
code(r'''
PR = load("outputs/results/pose_rules_heldout.json"); CA = load("outputs/results/fall_heldout_cauca.json")
SQ = load("outputs/results/fall_sequence_cauca.json")
rows, cms = [], []
for name, blk, src in [("Fall rule (pose), GMDCSA24 held-out", PR["fall"], "pose_rules_heldout.json"),
                       ("Crouch rule, UTD-MHAD held-out", PR["crouch"]["utd"], "pose_rules_heldout.json"),
                       ("Aggressive-motion rule, UTD-MHAD", PR["aggressive_motion"]["utd"], "pose_rules_heldout.json"),
                       ("Aggressive-motion rule, KTH (low resolution)", PR["aggressive_motion"]["kth"], "pose_rules_heldout.json"),
                       ("Fall classifier (live forest), CAUCAFall, original threshold", CA["classifier"], "fall_heldout_cauca.json"),
                       ("Fall rule, CAUCAFall", CA["rule"], "fall_heldout_cauca.json")]:
    m = from_cm(blk["confusion_matrix"]); assert abs(m["Recall"] - blk["recall"]) < 1e-3
    rows.append({"Model": name, **m, "AUC": blk.get("auc"), "Source": "outputs/results/" + src}); cms.append((name, blk["confusion_matrix"]))
for k, name in [("live_forest", "Fall classifier at the live strict threshold, CAUCAFall"), ("average", "Forest + 1D-CNN sequence model (not live)")]:
    b = SQ[k]; n_pos, n_neg = SQ["falls"], SQ["n"] - SQ["falls"]
    rows.append({"Model": name, **from_cm(from_rates(b["recall"], b["false_alarm_rate"], n_pos, n_neg)), "AUC": b["auc"],
                 "Threshold": b.get("threshold", SQ["threshold"]), "Source": "outputs/results/fall_sequence_cauca.json"})
distress_tab = table(rows); distress_tab
''')
code(r'''
plot_cms(cms, ncols=3, labels=("normal", "event"))
bars(distress_tab, "Distress models on held-out data")
''')
code(r'''
PC = load("outputs/results/posture_cues.json")["cues"]
post = pd.DataFrame([{"Cue": k, "Precision": v.get("precision"), "Recall": v.get("recall"), "F1": v.get("f1"),
                      "False alarms": v.get("false_alarm_rate"), "Positive clips": v.get("positive_clips"),
                      "Note": v.get("note")} for k, v in PC.items()]).set_index("Cue")
print("Posture cues alone on held-out clips (source: outputs/results/posture_cues.json)"); post
''')
code(r'''
E10 = load("outputs/experiments/*_e10_fall_v8m/summary.json"); E7 = load("outputs/experiments/*_e7_pose_models/summary.json")
def flat_models(d):
    for k, v in d.items():
        if isinstance(v, dict) and "auc" in v and any("recall" in x for x in v):
            yield k, v
        elif isinstance(v, dict):
            yield from flat_models(v)
NAMES = {"live": "yolov8m-pose, live tracker (E10)", "age90_iou_cos": "yolov8m-pose, looser tracker (E10)"}
rows = [{"Pose model / tracker (fall classifier, LOSO, 230 clips)": NAMES.get(k, f"{k}-pose (E7)"), "AUC": v["auc"],
         "Recall at 5% false alarms": v.get("recall_at_5pct_fpr", v.get("recall_at_5pct")),
         "Recall at 10% false alarms": v.get("recall_at_10pct_fpr", v.get("recall_at_10pct")),
         "Source": src} for src, d in [(rel("outputs/experiments/*_e7_pose_models/summary.json"), E7),
                                       (rel("outputs/experiments/*_e10_fall_v8m/summary.json"), E10)] for k, v in flat_models(d)]
pd.DataFrame(rows).set_index("Pose model / tracker (fall classifier, LOSO, 230 clips)")
''')
code(r'''
EM, EC = load("outputs/results/emotion_fer2013.json"), load("outputs/results/emotion_cue.json")
print(f"Emotion CNN, FER-2013 official test ({EM['n_test']} faces): accuracy {EM['test_accuracy']:.3f}, macro F1 {EM['test_macro_f1']:.3f}")
print("As a distress cue on our clips:", {k: v for k, v in EC.items() if k != "data_source"}, "-> not used in alerts")
''')

# ---------------------------------------------------------------- suspicious
md("""
## 6. Suspicious activity (paper 3): per-person CNN-LSTM on UCF-Crime
Video-level labels (normal vs Assault / Burglary / Fighting / Robbery / Shoplifting). "Suspicious" = any person's score above
the threshold chosen on validation. Six-class naming is reported too; it is unreliable (few test videos per class).
""")
code(r'''
P3 = load("outputs/results/e4_person_crime.json"); U = load("outputs/results/e3_ucf.json")
rows = []
for split in ("val", "test"):
    b = P3[split]; n_neg = b["n"]["Normal"]; n_pos = sum(v for k, v in b["n"].items() if k != "Normal")
    rows.append({"Model": f"Per-person CNN-LSTM, suspicious vs normal ({split})",
                 **from_cm(from_rates(b["recall_at_threshold"], b["false_alarm_rate"], n_pos, n_neg)),
                 "AUC": b["suspicious_auc"], "Threshold": P3["threshold"], "Source": "outputs/results/e4_person_crime.json"})
sus_tab = table(rows)
extra = pd.DataFrame({"6-class accuracy": [P3["val"]["six_class_accuracy"], P3["test"]["six_class_accuracy"]],
                      "6-class macro F1": [P3["val"]["six_class_macro_f1"], P3["test"]["six_class_macro_f1"]]},
                     index=["val", "test"])
display(sus_tab); display(extra)
''')
code(r'''
classes = ["Normal", "Assault", "Burglary", "Fighting", "Robbery", "Shoplifting"]
cm6 = np.asarray(P3["test"]["confusion"]); fig, ax = plt.subplots(figsize=(5.4, 4.6)); ax.imshow(cm6, cmap="Blues")
for i in range(6):
    for j in range(6):
        ax.text(j, i, cm6[i, j], ha="center", va="center", fontsize=9, color="white" if cm6[i, j] > cm6.max() / 2 else "black")
ax.set_xticks(range(6), classes, rotation=40, fontsize=8); ax.set_yticks(range(6), classes, fontsize=8)
ax.set_title("Per-person model, UCF-Crime test: 6-class confusion (rows = truth)", fontsize=9); plt.tight_layout(); plt.show()
pc = pd.DataFrame(U["per_class"]).T.rename(columns={"f1": "F1", "auc_one_vs_rest": "AUC one-vs-rest"})
print(f"Scene-level UCF model (outputs/results/e3_ucf.json): anomaly vs normal AUC {U['anomaly_vs_normal_auc']:.3f}, "
      f"6-class accuracy {U['test_accuracy']:.3f}, macro F1 {U['test_macro_f1']:.3f}"); pc
''')

# ---------------------------------------------------------------- system
md("""
## 7. The unified system (all modules and the alert logic together)
**RWF-2000 test, whole pipeline** (frozen system, strict 5% setting, 18 Dec): did each module alert on a fight clip?
Distress is *expected* to stay silent on fights, so its "recall" here is a cross-category false-alarm check, not a weakness.
""")
code(r'''
pipe = F["pipeline"]; rows, cms = [], []
for k, name in [("violence_alert", "Violence alert"), ("suspicious_alert", "Suspicious alert"),
                ("distress_alert", "Distress alert (should stay silent)"), ("any_alert", "Any alert")]:
    rows.append({"Model": name, **from_cm(pipe[k]["confusion_matrix"]), "Source": src_f}); cms.append((name, pipe[k]["confusion_matrix"]))
display(table(rows)); plot_cms(cms, labels=("no fight", "fight"))
''')
code(r'''
SF = load("outputs/results/system_heldout_falls.json")
rows = [{"Model": k, **from_cm(v["confusion_matrix"]), "AUC": v["auc"], "Threshold": v["threshold"],
         "Source": "outputs/results/system_heldout_falls.json (17 Dec system)"} for k, v in SF["systems"].items()]
print("Held-out falls (GMDCSA24 subjects 1 and 4, 69 clips) through the 17 Dec system variants:"); table(rows)
''')
code(r'''
FA = load("outputs/results/false_alarms_current.json")
print(f"MEVA normal school footage ({FA['hours']:.2f} h, {FA['windows']} windows, {FA['fraction_of_windows_with_a_person']:.0%} with a person):")
pd.DataFrame({"alerts": FA["alerts"], "alerts per hour": FA["alerts_per_hour"]})
''')
code(r'''
B = load("outputs/results/alarm_budget_sweep.json")
rows = [{"Budget (share of normal clips flagged)": r["budget"], "Module": m, "Threshold": r[m]["threshold"],
         "Recall": r[m]["recall"], "False alarms": r[m]["false_alarm_rate"]} for r in B["rows"] for m in ("violence", "fall", "suspicious")]
print("How the alert budget trades recall for false alarms (validation / tuning data; outputs/results/alarm_budget_sweep.json).")
print("Violence recall on RWF val, fall recall LOSO on the distress clips, suspicious recall on UCF val. Live: 10% standard, 5% strict.")
sweep = pd.DataFrame(rows).pivot(index="Budget (share of normal clips flagged)", columns="Module", values=["Recall", "False alarms"]); sweep
''')

# ---------------------------------------------------------------- explanations, speed
md("""
## 8. Do the explanations reflect what the model uses? (deletion test, 120 validation fight clips)
If the highlighted evidence matters, deleting it should lower the violence score more than deleting random evidence.
""")
code(r'''
Fa = load("outputs/results/faithfulness.json")
pd.DataFrame({k: v for k, v in Fa.items() if isinstance(v, dict)}).T[["top_drop", "random_drop", "difference", "ci_low", "ci_high"]]
''')
md("## 9. Speed of each mode (M4 MacBook Air, 6 short clips, wall time including model loading)")
code(r'''
rows = []
for pattern in ("outputs/experiments/*_modes_benchmark/summary.json", "outputs/experiments/*_modes_benchmark_videomae/summary.json"):
    d = load(pattern)
    for mode, v in d["summary"].items():
        if v["ok"]:  # the offline run of high accuracy failed (no VideoMAE files offline); its online rerun is the second file
            rows.append({"Mode": mode, "frames/s processed": v["mean_fps_processed"], "runs ok": f"{v['ok']}/{v['runs']}",
                         "Source": rel(pattern)})
pd.DataFrame(rows).set_index("Mode")
''')

# ---------------------------------------------------------------- summary
md("""
## 10. Summary and honest limits
""")
code(r'''
summary = pd.concat([
    rwf_test.loc[["CATA @standard alert setting", "CATA + frozen CLIP ensemble @standard alert setting",
                  "VideoMAE fine-tuned on our train split"]],
    rlvs_tab.iloc[[0, 3]], distress_tab.iloc[[0, 4]], sus_tab.iloc[[1]]])
summary.insert(0, "Data", ["RWF test"] * 3 + ["RLVS test"] * 2 + ["GMDCSA24 held-out", "CAUCAFall (orig. threshold)"] + ["UCF-Crime test"])
summary[["Data", "Accuracy", "Precision", "Recall", "F1", "False alarms", "AUC"]]
''')
md("""
1. **Violence.** The paper-1 CATA reproduction reaches AUC 0.87 on the RWF test (validation 0.91), below the published
   ~94% accuracy; its three variants are statistically tied. A ViT backbone fine-tuned under the same CATA head (E14/E15b)
   lifts validation AUC to about 0.97 and, on RLVS which it never saw, finds far more fights at fewer false alarms. It has no RWF
   test number because the test set was not read a third time. Fine-tuned VideoMAE remains the strongest benchmark.
2. **Distress.** The fall classifier beats the hand-written rule on CAUCAFall (F1 0.81 vs 0.77). At strict thresholds,
   recall is modest: the alert budget trades missed falls for few false alarms. Hands-over-face and raising-hands cues cannot be
   evaluated (no labelled clips). The emotion model works on FER-2013 but carries no signal on our distress clips.
3. **Suspicious activity.** Separating suspicious from normal videos works moderately (AUC about 0.83 on test); naming the
   crime category does not (macro F1 about 0.30, a handful of test videos per class).
4. **System.** On RWF test fights, the distress module stays silent (correct), but the suspicious module also fires on many
   fights, and on staged falls the scene models fire too (cross-category alerts). No single labelled set yet tests all three
   categories through the current pipeline; that unified evaluation is the next experiment.
5. **Caveats.** Validation numbers are optimistic (thresholds and epochs chosen on them); several held-out sets are small;
   bootstrap CIs are over source groups; violence-person attribution is a heuristic with no ground truth yet.
""")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "uniguard", "display_name": "UniGuard (.venv)", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(s) if kind == "md" else nbf.v4.new_code_cell(s) for kind, s in CELLS]
    return nb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-run", action="store_true")
    nb = build()
    if not ap.parse_args().no_run:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=600, kernel_name="uniguard", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb, OUT)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()

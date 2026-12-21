"""Build and execute notebooks/UniGuard_accuracy_addendum.ipynb: accuracy for every model (an addition to the main
analysis notebook, which is left unchanged).

    python scripts/build_accuracy_notebook.py

Adds what the main notebook lacks: accuracy and balanced accuracy for every model in one place, including models that the
main notebook showed with AUC only (BiLSTM heads per seed, frozen CLIP / DINOv2 heads, per-seed fine-tuned backbones) and
operating points that were saved only as rates (posture cues, pose models). All values are read or recomputed from saved
result files; nothing is typed in by hand. The RWF test set is not re-read.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "UniGuard_accuracy_addendum.ipynb"
CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("md", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# UniGuard: accuracy of every model (addendum)
An addition to `UniGuard_quantitative_analysis.ipynb` (unchanged). It collects **accuracy** for every model in one place and
fills in accuracy where the main notebook had only AUC or rates.

- **Accuracy** = correct clips / all clips, at a stated threshold. It depends on the threshold *and* on the class mix: on a
  set with 150 normal and 47 suspicious videos, saying "normal" for everything already scores 76%.
- **Balanced accuracy** = (recall + specificity) / 2: the average of the accuracy on events and on normal clips, so it is
  not inflated by an unbalanced set. It is shown next to accuracy everywhere.
- Every value is read or recomputed from a saved file (named in the Source column). Test = held out; validation = used for
  choosing thresholds / epochs (optimistic).
""")

code(r'''
import glob, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = Path.cwd() if (Path.cwd() / "src").is_dir() else Path.cwd().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from budget_sweep import threshold_for
from src.experts.violence_ensemble import ensemble
pd.set_option("display.precision", 3); pd.set_option("display.max_colwidth", 60)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

def latest(p):
    return Path(sorted(glob.glob(str(ROOT / p)))[-1])
def load(p):
    return json.loads(latest(p).read_text())
def rel(p):
    return str(latest(p).relative_to(ROOT))

def acc_cm(cm):
    """Accuracy and balanced accuracy from [[TN, FP], [FN, TP]] (rows = truth)."""
    (tn, fp), (fn, tp) = np.asarray(cm, dtype=float)
    rec, spec = tp / (tp + fn), tn / (tn + fp)
    return {"Accuracy": (tp + tn) / (tn + fp + fn + tp), "Balanced acc": (rec + spec) / 2, "Recall": rec,
            "Specificity": spec, "n": int(tn + fp + fn + tp)}

def cm_scores(y, s, t):
    y, p = np.asarray(y).astype(bool), np.asarray(s) >= t
    return [[int((~y & ~p).sum()), int((~y & p).sum())], [int((y & ~p).sum()), int((y & p).sum())]]

def cm_rates(recall, fa, n_pos, n_neg):
    tp, fp = round(recall * n_pos), round(fa * n_neg)
    return [[n_neg - fp, fp], [n_pos - tp, tp]]

def row(model, data, cm, threshold=None, source="", note=""):
    return {"Model": model, "Data": data, **acc_cm(cm), "Threshold": threshold, "Source": source, "Note": note}

COLS = ["Data", "Accuracy", "Balanced acc", "Recall", "Specificity", "Threshold", "n", "Note", "Source"]
def tab(rows):
    return pd.DataFrame(rows).set_index("Model")[COLS]
''')

md("## 1. Accuracy on held-out test sets (every model that has one)")
code(r'''
F = load("outputs/results/final_rwf_test.json"); E13 = load("outputs/experiments/*_e13_second_test/summary.json")
E2 = load("outputs/results/e2_videomae_summary.json"); E1 = load("outputs/results/e1_test_summary.json")
rows = []
for k, name in [("baseline", "P1 baseline MobileNetV2-LSTM"), ("finetuned", "P1 fine-tuned MobileNetV2-LSTM"),
                ("cata", "P1 CATA"), ("videomae_finetuned", "Fine-tuned VideoMAE")]:
    s = F["scorers"][k]; rows.append(row(name, "RWF test (400)", s["confusion_matrix"], s["threshold"], "final_rwf_test.json"))
for k, name in [("cata", "P1 CATA"), ("ensemble", "CATA + frozen CLIP ensemble")]:
    for setting in ("standard", "strict"):
        s = E13[k][setting]
        rows.append(row(f"{name} ({setting} alert threshold)", "RWF test (400)", s["confusion_matrix"], s["threshold"],
                        rel("outputs/experiments/*_e13_second_test/summary.json")))
s = E2["test"]["maxF1"]
rows.append(row("Pretrained VideoMAE (lmazzon70)", "RWF test (400)", s["confusion_matrix"], s["threshold"], "e2_videomae_summary.json"))
test_rows = rows
bilstm_test = pd.DataFrame({v: {"Accuracy": E1["ensemble_ci"][v]["acc"], "95% CI": E1["ensemble_ci"][v]["acc_ci95"]}
                            for v in ("mean", "attn", "cata")}).T
bilstm_test.index = [f"BiLSTM-{v} on frozen MobileNetV2 (3-seed ensemble)" for v in bilstm_test.index]
''')
code(r'''
cata_t = pd.read_csv(ROOT / "cache/kaggle_runs/confirm-scores/out/rlvs_test.csv")
dino = pd.read_csv(ROOT / "cache/kaggle_runs/e15-rlvs-dino/out/rlvs_test_dino.csv").rename(columns={"dino": "dinoft"})
clip = pd.read_csv(ROOT / "cache/kaggle_runs/e15b-rlvs-clip/out/rlvs_test_dino.csv").rename(columns={"dino": "clipft"})
R = cata_t.merge(dino[["path", "dinoft"]], on="path").merge(clip[["path", "clipft"]], on="path"); yr = R.label.values
n_pos, n_neg = int(yr.sum()), int((yr == 0).sum())
thr = {"cata": E13["cata"]["standard"]["threshold"], "videomae": F["scorers"]["videomae_finetuned"]["threshold"],
       "dinoft": load("outputs/experiments/*_e15_dinov2_ft/rlvs.json")["threshold"],
       "clipft": load("outputs/experiments/*_e15b_clip_ft/rlvs.json")["threshold"]}
for col, name in [("cata", "P1 CATA"), ("videomae", "Fine-tuned VideoMAE"), ("dinoft", "Fine-tuned DINOv2 + CATA head"),
                  ("clipft", "Fine-tuned CLIP + CATA head")]:
    test_rows.append(row(name, "RLVS test (300, unseen)", cm_scores(yr, R[col], thr[col]), thr[col], "per-clip RLVS test scores"))
e = load("outputs/experiments/*_e12_rlvs_ensemble/summary.json")
test_rows.append(row("CATA + frozen CLIP ensemble", "RLVS test (300, unseen)",
                     cm_rates(e["ensemble"]["rlvs_test"]["recall"], e["ensemble"]["rlvs_test"]["false_alarm_rate"], n_pos, n_neg),
                     e["default_threshold"], rel("outputs/experiments/*_e12_rlvs_ensemble/summary.json")))
RL = load("cache/kaggle_runs/cata-rlvs2/out/cata_rlvs.json")["results"]
rlvs_trained = pd.DataFrame({f"P1 {k} (trained on RLVS)": {"Accuracy": v["test"]["accuracy"], "n": v["test"]["n"]} for k, v in RL.items()}).T
''')
code(r'''
PR = load("outputs/results/pose_rules_heldout.json"); CA = load("outputs/results/fall_heldout_cauca.json")
SQ = load("outputs/results/fall_sequence_cauca.json"); P3 = load("outputs/results/e4_person_crime.json")
test_rows += [row("Fall rule (pose)", "GMDCSA24 held-out (69)", PR["fall"]["confusion_matrix"], None, "pose_rules_heldout.json"),
              row("Crouch rule", "UTD-MHAD held-out (58)", PR["crouch"]["utd"]["confusion_matrix"], None, "pose_rules_heldout.json"),
              row("Aggressive-motion rule", "UTD-MHAD held-out (59)", PR["aggressive_motion"]["utd"]["confusion_matrix"], None,
                  "pose_rules_heldout.json"),
              row("Aggressive-motion rule", "KTH held-out (72)", PR["aggressive_motion"]["kth"]["confusion_matrix"], None,
                  "pose_rules_heldout.json", "fires on every clip (low resolution)"),
              row("Fall classifier (live forest)", "CAUCAFall (100)", CA["classifier"]["confusion_matrix"], None,
                  "fall_heldout_cauca.json", "original threshold, before the false-alarm cut"),
              row("Fall rule", "CAUCAFall (100)", CA["rule"]["confusion_matrix"], None, "fall_heldout_cauca.json")]
for k, name, note in [("live_forest", "Fall classifier (live forest)", "live strict threshold"),
                      ("average", "Forest + 1D-CNN sequence model", "not live (failed MEVA gate)")]:
    b = SQ[k]
    test_rows.append(row(name, "CAUCAFall (100)", cm_rates(b["recall"], b["false_alarm_rate"], SQ["falls"], SQ["n"] - SQ["falls"]),
                         b.get("threshold", SQ["threshold"]), "fall_sequence_cauca.json", note))
b = P3["test"]; npos = sum(v for k, v in b["n"].items() if k != "Normal")
test_rows.append(row("Per-person CNN-LSTM, suspicious vs normal", "UCF-Crime test (197)",
                     cm_rates(b["recall_at_threshold"], b["false_alarm_rate"], npos, b["n"]["Normal"]), P3["threshold"],
                     "e4_person_crime.json", "150 normal / 47 suspicious: accuracy inflated, see balanced"))
pipe = F["pipeline"]
for k, name in [("violence_alert", "Whole system: violence alert"), ("any_alert", "Whole system: any alert")]:
    test_rows.append(row(name, "RWF test (400)", pipe[k]["confusion_matrix"], None, "final_rwf_test.json", "strict 5% setting"))
test_acc = tab(test_rows); test_acc
''')
code(r'''
EM, U = load("outputs/results/emotion_fer2013.json"), load("outputs/results/e3_ucf.json")
multi = pd.DataFrame([
    {"Model": "Emotion CNN (7 emotions)", "Data": f"FER-2013 test ({EM['n_test']})", "Accuracy": EM["test_accuracy"],
     "Macro F1": EM["test_macro_f1"], "Source": "emotion_fer2013.json"},
    {"Model": "Per-person CNN-LSTM, 6 classes", "Data": "UCF-Crime test (197)", "Accuracy": P3["test"]["six_class_accuracy"],
     "Macro F1": P3["test"]["six_class_macro_f1"], "Source": "e4_person_crime.json"},
    {"Model": "Scene-level UCF model, 6 classes", "Data": "UCF-Crime test (197)", "Accuracy": U["test_accuracy"],
     "Macro F1": U["test_macro_f1"], "Source": "e3_ucf.json"}]).set_index("Model")
print("Multi-class models (accuracy over all classes; macro F1 treats every class equally):"); display(multi)
print("BiLSTM heads on the RWF test, accuracy with 95% bootstrap CI (e1_test_summary.json):"); display(bilstm_test)
print("Paper-1 models trained and tested on RLVS, at 0.5 (cata_rlvs.json):"); display(rlvs_trained)
''')
code(r'''
head = test_acc[test_acc.Data.str.startswith(("RWF test", "RLVS", "CAUCAFall", "UCF", "GMDCSA"))]
ax = head[["Accuracy", "Balanced acc"]].set_index(head.index + "  |  " + head.Data).plot.barh(
    figsize=(9, 0.32 * len(head) + 1.2), width=0.8, color=["#1f77b4", "#ff7f0e"])
ax.set_xlim(0, 1); ax.invert_yaxis(); ax.set_title("Accuracy and balanced accuracy on held-out test sets", fontsize=10)
ax.legend(loc="lower right", fontsize=8); ax.tick_params(axis="y", labelsize=7); plt.tight_layout(); plt.show()
''')

md("""
## 2. Accuracy on our RWF validation split (256 clips: 145 fights, 111 non-fights)
Includes the models the main notebook showed with AUC only. Two thresholds: 0.5, and the 10% false-alarm budget
(threshold flagging 10% of validation non-fights). Per seed where seeds were trained separately.
""")
code(r'''
rows = []
for f in sorted((ROOT / "cache/uniguard_out/results").glob("preds_val_*_seed*.csv")):  # validation predictions (never test)
    d = pd.read_csv(f); variant, seed = f.stem.replace("preds_val_", "").split("_seed")
    j = json.loads((ROOT / f"cache/uniguard_out/results/e1_{variant}_seed{seed}.json").read_text())
    for t, label in ((0.5, "0.5"), (j["val"]["threshold"], "val max-F1"), (threshold_for(d.score[d.label == 0], 0.10), "10% budget")):
        rows.append(row(f"BiLSTM-{variant} frozen MobileNetV2, seed {seed} @{label}", "RWF val", cm_scores(d.label, d.score, t), t,
                        f"cache/uniguard_out/results/{f.name}"))
E5 = load("outputs/experiments/*_e5_backbones/summary.json")
for name, r in E5["runs"].items():
    for run in r["runs"]:
        v = run["val"]
        rows.append({"Model": f"E5 frozen {name.replace('/', ' features, ')} head, seed {run['seed']} @val max-F1",
                     "Data": "RWF val", "Accuracy": v["acc"], "Recall": v["recall"], "Threshold": v["threshold"], "n": 256,
                     "Source": rel("outputs/experiments/*_e5_backbones/summary.json"), "Note": "stored accuracy"})
y = np.load(ROOT / "cache/kaggle_runs/cata-thresholds/out/cata_val_scores.npz")["labels"]
def seed_files(run, prefix):
    return sorted((ROOT / run).glob(f"{prefix}_s*_val.npz"))
for run, prefix, name in [("cache/kaggle_runs/e14-ft-clip/out", "clip_b16_b2", "Fine-tuned CLIP + CATA head"),
                          ("cache/kaggle_runs/e14-ft-dinov2/out", "dinov2_base_b2", "Fine-tuned DINOv2 + CATA head")]:
    for f in seed_files(run, prefix):
        z = np.load(f); assert (z["labels"] == y).all()
        rows.append(row(f"{name}, seed {f.stem.split('_s')[-1].split('_')[0]} @0.5", "RWF val", cm_scores(y, z["scores"], 0.5), 0.5,
                        str(f.relative_to(ROOT))))
e9 = np.load(latest("outputs/experiments/*_e9_clip_cata/val_scores.npz"))
for i, s in enumerate(e9["per_seed"]):
    rows.append(row(f"Frozen CLIP + CATA head (E9), seed {i} @0.5", "RWF val", cm_scores(y, s, 0.5), 0.5,
                    rel("outputs/experiments/*_e9_clip_cata/val_scores.npz")))
P1 = load("cache/kaggle_runs/cata-rwf/out/cata_rwf.json")["results"]
for k, v in P1.items():
    rows.append({"Model": f"P1 {k} (one seed) @0.5", "Data": "RWF val", "Accuracy": v["val"]["accuracy"], "Recall": v["val"]["recall"],
                 "Threshold": 0.5, "n": 256, "Source": "cache/kaggle_runs/cata-rwf/out/cata_rwf.json", "Note": "stored accuracy"})
FT = load("outputs/results/finetune_history.json"); best = max(FT["history"], key=lambda h: h["val_auc"])
rows.append({"Model": f"Fine-tuned VideoMAE (epoch {best['epoch']}, best val AUC) @0.5", "Data": "RWF val",
             "Accuracy": best["val_acc_at_0.5"], "Threshold": 0.5, "n": 256, "Source": "outputs/results/finetune_history.json",
             "Note": "stored accuracy"})
val_acc = pd.DataFrame(rows).set_index("Model").reindex(columns=COLS); val_acc
''')
code(r'''
print("Mean over seeds (accuracy at 0.5 / at the 10% budget where available):")
v = val_acc.copy(); v["family"] = v.index.str.replace(r", seed \d+", "", regex=True)
v.groupby("family")[["Accuracy", "Balanced acc"]].agg(["mean", "std", "count"])
''')
code(r'''
live = np.load(ROOT / "cache/kaggle_runs/cata-thresholds/out/cata_val_scores.npz")["scores"]
mean_seeds = lambda run, prefix: np.mean([np.load(f)["scores"] for f in seed_files(run, prefix)], 0)
curves = {"P1 CATA (live)": live, "Frozen CLIP + CATA head": e9["ensemble"], "CATA + frozen CLIP ensemble": ensemble(live, e9["ensemble"]),
          "Fine-tuned DINOv2 + CATA head": mean_seeds("cache/kaggle_runs/e14-ft-dinov2/out", "dinov2_base_b2"),
          "Fine-tuned CLIP + CATA head": mean_seeds("cache/kaggle_runs/e14-ft-clip/out", "clip_b16_b2")}
ts = np.linspace(0.01, 0.99, 99)
fig, ax = plt.subplots(figsize=(7, 4.3))
for name, s in curves.items():
    a = [acc_cm(cm_scores(y, s, t))["Accuracy"] for t in ts]
    ax.plot(ts, a, label=f"{name} (best {max(a):.3f} at {ts[int(np.argmax(a))]:.2f})")
ax.set_xlabel("threshold"); ax.set_ylabel("accuracy"); ax.set_ylim(0.4, 1)
ax.set_title("Accuracy depends on the threshold (RWF validation; the best point is in-sample)", fontsize=10)
ax.legend(fontsize=7, loc="lower center"); plt.show()
''')

md("""
## 3. Accuracy where only rates were saved
Posture cues and the pose-model comparison stored recall and false-alarm rates; with the known class sizes the confusion
matrix, and so the accuracy, follows exactly.
""")
code(r'''
PC = load("outputs/results/posture_cues.json")["cues"]; rows = []
for cue, v in PC.items():
    tp, pos, fp, neg = v.get("true_positive_clips"), v["positive_clips"], v["false_alarm_clips"], v["negative_clips"]
    if not pos:
        rows.append({"Model": f"Posture cue: {cue}", "Data": "held-out clips", "Specificity": 1 - fp / neg, "n": pos + neg,
                     "Note": "no clip with this posture: only false alarms measurable", "Source": "posture_cues.json"})
        continue
    rows.append(row(f"Posture cue: {cue}", f"held-out clips ({pos + neg})", [[neg - fp, fp], [pos - tp, tp]], None,
                    "posture_cues.json", "lying down: fall clips as a proxy" if cue == "lying down" else ""))
for pattern, tag in [("outputs/experiments/*_e7_pose_models/summary.json", "E7"), ("outputs/experiments/*_e10_fall_v8m/summary.json", "E10")]:
    d = load(pattern); models = d.get("models") or d.get("settings")
    for k, v in models.items():
        n_pos = v.get("falls", 109); n_neg = v.get("clips", 230) - n_pos
        label = {"live": "yolov8m-pose, live tracker", "age90_iou_cos": "yolov8m-pose, looser tracker"}.get(k, f"{k}-pose")
        for fa in (0.05, 0.10):
            r = v[f"recall_at_{int(fa * 100)}pct_fpr"]
            rows.append(row(f"Fall classifier with {label} ({tag}) @{int(fa * 100)}% false alarms", "LOSO, 230 clips",
                            cm_rates(r, fa, n_pos, n_neg), None, rel(pattern), "out-of-fold, leave one subject out"))
tab(rows)
''')

md("""
## 4. Reading the accuracy numbers
- On balanced sets (RWF test 200/200, RLVS 150/150) accuracy and balanced accuracy agree; on unbalanced ones (UCF-Crime
  150/47, CAUCAFall strict threshold) accuracy can look good while recall is poor: use balanced accuracy there.
- Accuracy at the alert thresholds is lower than the best possible accuracy because those thresholds are chosen for few false
  alarms, not for accuracy (see the threshold curve in section 2).
- Validation accuracies are optimistic: thresholds and epochs were picked on the same clips.
""")


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "uniguard", "display_name": "UniGuard (.venv)", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=600, kernel_name="uniguard", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb, OUT)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()

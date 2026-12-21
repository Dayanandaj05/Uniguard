"""One simple chart: test accuracy per category (live model on its held-out test set), read from the result files.

    python scripts/plot_accuracy_by_category.py   -> outputs/showcase/accuracy_by_category.png
"""
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt

load = lambda p: json.loads(Path(sorted(glob.glob(p))[-1]).read_text())
F = load("outputs/results/final_rwf_test.json")
CA = load("outputs/results/fall_heldout_cauca.json")["classifier"]["confusion_matrix"]
P3 = load("outputs/results/e4_person_crime.json")["test"]
E15 = load("outputs/experiments/*_e15b_clip_ft/rlvs.json")["rlvs_test"]
acc_cm = lambda cm: (cm[0][0] + cm[1][1]) / sum(map(sum, cm))
n_pos = sum(v for k, v in P3["n"].items() if k != "Normal"); n_neg = P3["n"]["Normal"]
sus = (P3["recall_at_threshold"] * n_pos + (1 - P3["false_alarm_rate"]) * n_neg) / (n_pos + n_neg)
bars = [("Violence\nCATA\nRWF-2000 test (400)", F["scorers"]["cata"]["accuracy"], "#d62728"),
        ("Violence (optional)\nfine-tuned CLIP\nRLVS test (300)", (E15["recall"] + 1 - E15["false_alarm_rate"]) / 2, "#f4a3a3"),
        ("Distress (falls)\nfall classifier\nCAUCAFall (100)", acc_cm(CA), "#1f77b4"),
        ("Suspicious activity\nper-person CNN-LSTM\nUCF-Crime test (197)", sus, "#2ca02c")]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
b = ax.bar([x[0] for x in bars], [x[1] for x in bars], color=[x[2] for x in bars], width=0.6)
for r, (_, v, _) in zip(b, bars):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center", fontsize=12, fontweight="bold")
ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy on held-out test data"); ax.tick_params(axis="x", labelsize=8)
ax.spines[["top", "right"]].set_visible(False); ax.set_title("UniGuard: accuracy by category", fontsize=12)
plt.tight_layout(); Path("outputs/showcase").mkdir(parents=True, exist_ok=True)
plt.savefig("outputs/showcase/accuracy_by_category.png", dpi=150)
print({x[0].split(chr(10))[0]: round(x[1], 3) for x in bars})

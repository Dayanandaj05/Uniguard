"""Accuracy by category, before and after the overnight run, from the result files (the old chart is not touched).

    python scripts/overnight/plot_report.py     # writes outputs/overnight/accuracy_by_category_overnight.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID, OLD, NEW = "#0b0b0b", "#52514e", "#e1e0d9", "#a5a39c", "#2a78d6"


def load(p: str) -> dict:
    return json.loads(Path(p).read_text())


def main() -> None:
    violence, falls, ucf = (load(f"outputs/overnight/{n}.json") for n in ("violence", "falls", "ucf_test"))
    rows = load("configs/demo_results.json")["rows"]
    cauca = load("outputs/results/fall_heldout_cauca.json")["classifier"]["confusion_matrix"]
    old_fall = (cauca[0][0] + cauca[1][1]) / 100
    rlvs_old, person = rows[1], rows[4]
    panels = [
        ("Violence", [
            ("before", rows[0]["accuracy"], 0.5, "CATA\nRWF-2000 test\nn=400, thr. 0.691"),
            ("after", violence["rwf_test_primary"]["accuracy"], 0.5, "VideoMAE\nRWF-2000 test\nn=400, one read"),
            ("before", rlvs_old["accuracy"], 0.5, "CATA\nRLVS own split\nn=300"),
            ("after", violence["rlvs_out_of_fold"]["accuracy"], 0.5, "VideoMAE\nRLVS 5-fold CV\nn=2000")]),
        ("Falls (CAUCAFall)", [
            ("before", old_fall, 0.5, "v8n forest\nother datasets\nn=100"),
            ("after", falls["secondary_cross_dataset"]["acc"]["accuracy"], 0.5, "v8m forest\nother datasets\nn=100*"),
            ("after", falls["primary_leave_one_subject_out"]["acc"]["accuracy"], 0.5,
             "v8m forest\nleave 1 subject\nout, n=100")]),
        ("Suspicious (UCF-Crime)", [
            ("before", person["accuracy"], person["majority_baseline"], "per-person\ntest list\nn=197"),
            ("after", ucf["accuracy"], ucf["majority_baseline_accuracy"], "scene MIL\ntest list\nn=196")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8), sharey=True, gridspec_kw={"width_ratios": [4, 3, 2]})
    for ax, (title, bars) in zip(axes, panels):
        for i, (kind, value, base, _) in enumerate(bars):
            ax.bar(i, value, width=0.62, color=OLD if kind == "before" else NEW)
            ax.hlines(base, i - 0.36, i + 0.36, color=INK, linestyle=(0, (3, 2)), linewidth=1.2)
            ax.text(i, value + 0.012, f"{value:.1%}", ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(range(len(bars)), [b[3] for b in bars], fontsize=8.5, color=MUTED)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.set_ylim(0, 1.08)
        ax.axhline(0.9, color=MUTED, linewidth=0.8)
        ax.yaxis.grid(True, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=OLD), plt.Rectangle((0, 0), 1, 1, color=NEW),
               plt.Line2D([], [], color=INK, linestyle=(0, (3, 2))), plt.Line2D([], [], color=MUTED, linewidth=0.8)]
    fig.legend(handles, ["before", "overnight", "majority guess", "90% target"], loc="upper right", ncol=4,
               frameon=False, fontsize=9)
    fig.suptitle("Accuracy by category (different protocols are not comparable)", x=0.01, ha="left", fontsize=13)
    r = falls["secondary_cross_dataset"]["recall85"]["accuracy"]
    fig.text(0.01, 0.012, f"* {r:.0%} at the second pre-declared threshold. Suspicious balanced accuracy: before "
             f"{person['balanced_accuracy']:.1%}, overnight {ucf['balanced_accuracy']:.1%}. Only the CATA model (violence), "
             "the v8n forest and the per-person model are in demo-safe.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    fig.savefig("outputs/overnight/accuracy_by_category_overnight.png", dpi=150)


if __name__ == "__main__":
    main()

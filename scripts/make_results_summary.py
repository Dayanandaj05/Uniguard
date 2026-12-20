"""Build docs/RESULTS.md: the headline numbers for the report, each read from the JSON file that produced it.

    python scripts/make_results_summary.py

Nothing is typed by hand: every cell names its source file, and a missing file or key shows as "missing". Rerun after new results.
"""
from __future__ import annotations

import glob
import json
from functools import reduce
from pathlib import Path
from typing import Any

OUT = Path("docs/RESULTS.md")


def latest(pattern: str) -> str:
    """Newest dated experiment file matching the pattern (or the pattern itself)."""
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else pattern


FINAL = "outputs/results/final_rwf_test.json"
E5 = latest("outputs/experiments/*_e5_backbones/summary.json")
E7 = latest("outputs/experiments/*_e7_pose_models/summary.json")
E10 = latest("outputs/experiments/*_e10_fall_v8m/summary.json")
E11 = latest("outputs/experiments/*_e11_clip_fair/summary.json")
E12 = latest("outputs/experiments/*_e12_rlvs_ensemble/summary.json")
E13 = latest("outputs/experiments/*_e13_second_test/summary.json")
E15B = latest("outputs/experiments/*_e15b_clip_ft/summary.json")
E15B_R = latest("outputs/experiments/*_e15b_clip_ft/rlvs.json")
E15D_R = latest("outputs/experiments/*_e15_dinov2_ft/rlvs.json")
E14C = latest("cache/kaggle_runs/e14-ft-clip/out/e14_clip_b16.json")
E14D = latest("cache/kaggle_runs/e14-ft-dinov2/out/e14_dinov2_base.json")

# (table, row label, column label, file, dotted key path, format)
CELLS: list[tuple[str, str, str, str, str, str]] = [
    # RWF-2000 test, first access (18 Dec)
    *[("rwf_test_1", lab, col, FINAL, f"scorers.{k}.{m}", f)
      for lab, k in (("MobileNetV2 frozen + BiLSTM (paper-1 baseline)", "baseline"), ("MobileNetV2 fine-tuned + BiLSTM", "finetuned"),
                     ("CATA (paper 1, live) at 0.5", "cata"), ("CATA at deployed strict threshold", "cata_deployed_threshold"),
                     ("VideoMAE fine-tuned (benchmark)", "videomae_finetuned"))
      for col, m, f in (("AUC", "auc", ".3f"), ("accuracy", "accuracy", ".3f"), ("recall", "recall", ".3f"),
                        ("false alarms", "false_alarm_rate", ".1%"))],
    # RWF-2000 test, second access (E13)
    *[("rwf_test_2", lab, "AUC", E13, f"auc.{k}.auc", ".3f") for lab, k in
      (("CATA", "cata"), ("CLIP-CATA (frozen CLIP + our CATA head)", "clipcata"), ("CATA + CLIP-CATA ensemble", "ens"))],
    *[("rwf_test_2_thr", f"{who} ({p})", col, E13, f"{k}.{p}.{m}", f)
      for who, k in (("Ensemble", "ensemble"), ("CATA", "cata")) for p in ("standard", "strict")
      for col, m, f in (("threshold", "threshold", ".3f"), ("accuracy", "accuracy", ".3f"), ("recall", "recall", ".3f"),
                        ("false alarms", "false_alarm_rate", ".1%"))],
    # validation AUC of backbones (our 256 validation clips)
    *[("val_backbones", lab, "mean val AUC", E5, f"runs.{k}.mean_val_auc", ".4f") for lab, k in
      (("frozen CLIP ViT-B/16 + CATA head", "clip_b16/cata"), ("frozen DINOv2-base + CATA head", "dinov2_base/cata"),
       ("frozen DINOv2-small + CATA head", "dinov2_small/cata"))],
    ("val_backbones", "CLIP ViT-B/16, last 2 blocks fine-tuned (E14)", "mean val AUC", E14C, "mean_val_auc", ".4f"),
    ("val_backbones", "DINOv2-base, last 2 blocks fine-tuned (E14)", "mean val AUC", E14D, "mean_val_auc", ".4f"),
    # cross-dataset (RLVS, never trained on)
    *[("rlvs", lab, col, E12, f"{k}.rlvs_test.{m}", f) for lab, k in
      (("CATA at live standard threshold", "cata_at_live_threshold"), ("CATA + CLIP-CATA ensemble", "ensemble"))
      for col, m, f in (("recall", "recall", ".3f"), ("false alarms", "false_alarm_rate", ".1%"))],
    ("rlvs", "Fine-tuned CLIP + CATA head (E15b, optional mode)", "recall", E15B_R, "rlvs_test.recall", ".3f"),
    ("rlvs", "Fine-tuned CLIP + CATA head (E15b, optional mode)", "false alarms", E15B_R, "rlvs_test.false_alarm_rate", ".1%"),
    ("rlvs", "Fine-tuned DINOv2 + CATA head (E15)", "recall", E15D_R, "rlvs_test.recall", ".3f"),
    ("rlvs", "Fine-tuned DINOv2 + CATA head (E15)", "false alarms", E15D_R, "rlvs_test.false_alarm_rate", ".1%"),
    *[("budget", lab, col, E15B, f"scorers.{k}.{m}", f) for lab, k in
      (("CATA (live)", "live"), ("Fine-tuned CLIP + CATA head", "ft"), ("Fine-tuned CLIP + CATA ensemble", "ft_ensemble"))
      for col, m, f in (("val AUC", "val_auc", ".3f"), ("recall at 10% FA", "recall_at_budget", ".3f"),
                        ("MEVA alerts", "meva_violence_alerts", "d"), ("normal tuning clips alerted", "tuning_normal_clip_alert_rate", ".1%"))],
    # falls (leave one subject out, 230 clips)
    *[("falls", lab, col, E7, f"models.{k}.{m}", f) for lab, k in (("yolov8n-pose (live)", "yolov8n"), ("yolov8m-pose", "yolov8m"))
      for col, m, f in (("AUC", "auc", ".3f"), ("recall at 5% FA", "recall_at_5pct_fpr", ".3f"),
                        ("recall at 10% FA", "recall_at_10pct_fpr", ".3f"))],
    ("falls", "yolov8m-pose", "MEVA fall alerts", E10, "settings.live.meva_fall_alerts", "d"),
    ("falls", "yolov8n-pose (live)", "MEVA fall alerts", E10, "live_meva_fall_alerts", "d"),
    # deployed pipeline on RWF test (first access)
    *[("pipeline", lab, col, FINAL, f"pipeline.{k}.{m}", f) for lab, k in
      (("Violence alert", "violence_alert"), ("Suspicious alert", "suspicious_alert"), ("Distress alert", "distress_alert"),
       ("Any alert", "any_alert"))
      for col, m, f in (("precision", "precision", ".3f"), ("recall", "recall", ".3f"), ("false alarms", "false_alarm_rate", ".1%"))],
]

TITLES = {
    "rwf_test_1": "RWF-2000 test (400 clips), first test access, 18 Dec",
    "rwf_test_2": "RWF-2000 test, second test access (E13): AUC",
    "rwf_test_2_thr": "RWF-2000 test, second test access (E13): at frozen thresholds",
    "val_backbones": "Our RWF validation split (256 clips): backbones under our CATA head, mean of 3 seeds",
    "rlvs": "RLVS test (300 clips, cross-dataset, never trained on): violence",
    "budget": "Our RWF validation, threshold at 10% of its non-fights for every scorer (E15b); MEVA and tuning alerts replayed",
    "falls": "Falls: 230 staged clips, leave one subject out; MEVA normal footage (0.67 h)",
    "pipeline": "Deployed pipeline (strict setting) on RWF-2000 test, first access",
}


def get(file: str, path: str) -> Any:
    try:
        return reduce(lambda d, k: d[k], path.split("."), json.loads(Path(file).read_text()))
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None


def main() -> None:
    lines = ["# UniGuard results (generated)", "",
             "Built by `python scripts/make_results_summary.py` from the JSON files named under each table. Do not edit by hand.", ""]
    for table, title in TITLES.items():
        cells = [c for c in CELLS if c[0] == table]
        rows = list(dict.fromkeys(c[1] for c in cells))
        cols = list(dict.fromkeys(c[2] for c in cells))
        files = sorted({c[3] for c in cells})
        lines += [f"## {title}", "", "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for r in rows:
            vals = []
            for col in cols:
                hit = [c for c in cells if c[1] == r and c[2] == col]
                v = get(hit[0][3], hit[0][4]) if hit else None
                vals.append("" if not hit else "missing" if v is None else format(v, hit[0][5]))
            lines.append(f"| {r} | " + " | ".join(vals) + " |")
        lines += ["", "Source: " + ", ".join(f"`{f}`" for f in files), ""]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

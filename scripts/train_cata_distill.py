"""Distil the fine-tuned VideoMAE into the paper-1 CATA model (Kaggle GPU).

The student is the SAME CATA network as the live one (MobileNetV2 + BiLSTM + motion-aware attention). It is trained
on our RWF train split with its labels AND on soft targets from the VideoMAE teacher, which also labels clips the
student could not use before: the RLVS train split (its labels are ignored) and 5 s windows of UCF-Crime NORMAL
training videos. Soft loss: BCE between sigmoid(student_logit / T) and sigmoid(teacher_logit / T), T = 2; hard loss
(RWF labels) weight 0.5. The official RWF test folder is never read; RLVS test is scored, never trained on.
The epoch is picked on RWF validation AUC (as for the live CATA).

ADOPTION RULE, fixed before any run (2 seeds, mean over seeds unless stated):
  (1) RWF validation AUC >= 0.932   (the live CATA has 0.912; +0.02)
  (2) RLVS test AUC >= 0.921        (the live CATA, RWF-only training, has 0.921)
  (3) recall at 5% false alarms on held-out UCF normal windows >= 0.83 (the RWF-only retraining gave 0.83)
If all three hold, the seed with the highest RWF validation AUC replaces the live CATA (alert thresholds are re-tuned
by the usual 10% budget procedure, and the RWF test is scored once more for that model only, and disclosed).
Otherwise nothing changes.

Kaggle:
  python scripts/kaggle_job.py --user dayanandaj --name cata-distill --datasets vulamnguyen/rwf2000 \
     mohamedmustafa/real-life-violence-situations-dataset --kernels dayanandaj/uniguard-finetune-vmae \
     -- scripts/train_cata_distill.py --seeds 0 1
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_rwf import MEAN, STD, motion_energy
from score_confirm import from_output
from src.models.cata import Model
from train_cata import CONFIGS, load_small, predict, rlvs_items, rwf_items
from train_cata_v2 import augment, normal_windows, read_dense, recall_at_budget, stack

TEMPERATURE, HARD_WEIGHT = 2.0, 0.5
RULE = {"rwf_val_auc": 0.932, "rlvs_test_auc": 0.921, "recall_at_5pct": 0.83}


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def soft_target(teacher_logit: torch.Tensor, t: float = TEMPERATURE) -> torch.Tensor:
    return torch.sigmoid(teacher_logit / t)


def distill_loss(student_logit: torch.Tensor, teacher_logit: torch.Tensor, label: torch.Tensor, labelled: torch.Tensor,
                 t: float = TEMPERATURE, hard_weight: float = HARD_WEIGHT) -> torch.Tensor:
    """Soft BCE on every clip plus hard BCE on the clips that have a real label."""
    soft = torch.nn.functional.binary_cross_entropy_with_logits(student_logit / t, soft_target(teacher_logit, t))
    if not labelled.any():
        return soft
    hard = torch.nn.functional.binary_cross_entropy_with_logits(student_logit[labelled], label[labelled])
    return soft + hard_weight * hard


def teacher_scores(clips: np.ndarray, scorer) -> np.ndarray:
    """Teacher logits on the 16 uniform frames of each dense [N, DENSE, 224, 224, 3] clip."""
    picks = np.linspace(0, clips.shape[1] - 1, 16).round().astype(int)
    return np.array([logit(scorer(list(c[picks]))) for c in clips])


def fit(model, parts, val, device, epochs, seed):
    """parts: list of (clips, labels, teacher_logits, labelled?)."""
    index = [(p, i) for p, part in enumerate(parts) for i in range(len(part[1]))]
    groups = [{"params": model.head.parameters(), "lr": 5e-4},
              {"params": [q for q in model.backbone.parameters() if q.requires_grad], "lr": 3e-5}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    rng, order_rng = random.Random(seed), np.random.default_rng(seed)
    best, history, state = -1.0, [], None
    for epoch in range(epochs):
        model.train()
        total, order = 0.0, order_rng.permutation(len(index))
        for i in range(0, len(order) - 15, 16):
            batch = [index[j] for j in order[i:i + 16]]
            clips = [augment(parts[p][0][k], rng) for p, k in batch]
            x = torch.from_numpy(np.stack([(c.astype(np.float32) / 255.0 - MEAN) / STD for c in clips]))
            motion = torch.from_numpy(np.stack([motion_energy(c) for c in clips]))
            teacher = torch.tensor([float(parts[p][2][k]) for p, k in batch], device=device)
            label = torch.tensor([float(parts[p][1][k]) for p, k in batch], device=device)
            labelled = torch.tensor([bool(parts[p][3]) for p, k in batch], device=device)
            opt.zero_grad()
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                logits = model(x.permute(0, 1, 4, 2, 3).to(device), motion.to(device))
            loss = distill_loss(logits.float(), teacher, label, labelled)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        auc = float(roc_auc_score(val[1], predict(model, val[0], device)))
        history.append({"epoch": epoch, "loss": total / max(len(order) // 16, 1), "rwf_val_auc": auc})
        print(json.dumps(history[-1]), flush=True)
        if auc > best:
            best, state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return state, history


def decide(mean_rwf_val: float, mean_rlvs_test: float, mean_recall: float) -> tuple[bool, dict[str, bool]]:
    checks = {"rwf_val_auc": mean_rwf_val >= RULE["rwf_val_auc"], "rlvs_test_auc": mean_rlvs_test >= RULE["rlvs_test_auc"],
              "recall_at_5pct": mean_recall >= RULE["recall_at_5pct"]}
    return all(checks.values()), checks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="/kaggle/input")
    ap.add_argument("--split_csv", default="cache/uniguard_out/splits/rwf_split.csv")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many clips per set, one epoch")
    a = ap.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=True)
    from src.features.videomae import finetuned_scorer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def cut(items: list) -> list:
        return random.Random(0).sample(items, min(a.limit, len(items))) if a.limit else items

    roots = sorted({p.parent.parent for p in Path(a.root).rglob("train/Fight")})
    assert len(roots) == 1, roots
    rwf, rlvs = rwf_items(Path(a.split_csv), roots[0]), rlvs_items(Path(a.root))
    train = {"rwf": stack(cut(rwf["train"]), read_dense), "rlvs": stack(cut(rlvs["train"]), read_dense)}
    ucf_train, ucf_val = normal_windows(Path("/kaggle/temp/ucfn"), *((4, 2, 4) if a.limit else (200, 4, 80)))
    train["ucf"] = (ucf_train, np.zeros(len(ucf_train), int))
    held = {"rwf_val": stack(cut(rwf["val"]), load_small), "rlvs_test": stack(cut(rlvs["test"]), load_small),
            "ucf_val": (ucf_val, np.zeros(len(ucf_val), int))}
    print({k: len(v[1]) for k, v in (train | held).items()}, flush=True)

    teacher = finetuned_scorer(device, from_output("videomae_finetuned.pt"))
    parts = []
    for name, (clips, labels) in train.items():
        tl = teacher_scores(clips, teacher)
        parts.append((clips, labels, tl, name == "rwf"))
        print("teacher done", name, "mean P(fight)", float(np.mean(1 / (1 + np.exp(-tl)))), flush=True)
    t_held = {k: np.array([logit(teacher(list(c))) for c in clips]) for k, (clips, _) in held.items()}
    teacher_auc = {k: float(roc_auc_score(held[k][1], t_held[k])) for k in ("rwf_val", "rlvs_test")}
    print("teacher AUC", teacher_auc, flush=True)

    results = {"data_source": "RWF-2000 train (labels + teacher), RLVS train and UCF normal windows (teacher only); "
                              "evaluated on RWF val, RLVS test, UCF normal windows. Official RWF test not read.",
               "rule": RULE, "temperature": TEMPERATURE, "hard_weight": HARD_WEIGHT, "teacher_auc": teacher_auc, "runs": {}}
    for seed in a.seeds:
        random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
        model = Model(*CONFIGS["cata"]).to(device)
        state, history = fit(model, parts, held["rwf_val"], device, 1 if a.limit else a.epochs, seed)
        model.load_state_dict(state)
        torch.save(state, out / f"cata_distilled_seed{seed}.pt")
        scores = {k: predict(model, c, device) for k, (c, _) in held.items()}
        np.savez(out / f"cata_distilled_seed{seed}_scores.npz", **scores, **{f"{k}_labels": y for k, (_, y) in held.items()})
        y = held["rwf_val"][1]
        t, recall = recall_at_budget(scores["rwf_val"][y == 1], scores["ucf_val"])
        results["runs"][f"seed{seed}"] = {"history": history, "rwf_val_auc": float(roc_auc_score(y, scores["rwf_val"])),
                                          "rlvs_test_auc": float(roc_auc_score(held["rlvs_test"][1], scores["rlvs_test"])),
                                          "threshold_at_ucf_budget": t, "recall_at_5pct": recall}
        print(f"seed{seed}", json.dumps({k: v for k, v in results["runs"][f"seed{seed}"].items() if k != "history"}), flush=True)
        runs = results["runs"].values()
        mean = lambda k: float(np.mean([r[k] for r in runs]))
        ok, checks = decide(mean("rwf_val_auc"), mean("rlvs_test_auc"), mean("recall_at_5pct"))
        results |= {"means": {k: mean(k) for k in ("rwf_val_auc", "rlvs_test_auc", "recall_at_5pct")},
                    "rule_checks": checks, "decision": "adopt (best seed by RWF val AUC)" if ok else "keep the live CATA"}
        (out / "cata_distill.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

"""Does a small 1D-CNN on the pose sequence beat the 9-feature random forest for falls?

Inputs: keypoint clips of UR Fall + GMDCSA24 (tuning and held-out subjects) + Le2i (cache/distress_keypoints).
Both models use the SAME leave-one-group-out folds (group = subject or Le2i scene). Out-of-fold scores are pooled;
recall is read at the threshold that lets 5% of out-of-fold non-fall clips through (the live strict rule).
Per-frame channels of the sequence (torso lengths, so no dependence on image size): torso angle, hip height,
log bounding aspect, hip speed; resampled to 48 steps over each clip's longest-visible track. Training: 30 epochs,
AdamW, small noise and time-shift augmentation, 3 seeds averaged.

ADOPTION RULE, fixed before any result:
  (1) pooled out-of-fold recall at 5% false alarms of the CNN, or of the average of CNN and forest scores, is at least
      10 points above the forest's, and AUC is not lower by more than 0.02;
  (2) only then CAUCAFall (already used twice, no tuning) is scored once for that model: AUC not down more than 0.02
      against the live forest (0.906) and recall at its threshold not below the forest's.
Otherwise the live classifier stays. Writes outputs/results/fall_sequence_model.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.person.fall_classifier import clip_features, clip_score
from src.person.pose_rules import load_pose_rules_config

STEPS, SEEDS, EPOCHS, BUDGET = 48, (0, 1, 2), 30, 0.05
OLD = ("cache/distress_keypoints/fall_tuning", "cache/distress_keypoints/heldout/falls")
LE2I = "cache/distress_keypoints/le2i"


def sequence(clip: dict, cfg: dict) -> np.ndarray | None:
    """[4, STEPS] channels of the longest-visible track, or None if no usable track."""
    best, score = None, 0
    for t in clip["tracks"]:
        t = np.asarray(t, dtype=np.float64)
        vis = t[..., 2] >= cfg["conf_min"]
        n = int((vis[:, [5, 6]].any(1) & vis[:, [11, 12]].any(1)).sum())
        if n > score:
            best, score = (t, vis), n
    if best is None or score < 10:
        return None
    t, vis = best

    def mid(a: int, b: int) -> np.ndarray:
        n = vis[:, [a, b]].sum(1)
        pts = np.where(vis[:, [a, b], None], t[:, [a, b], :2], 0.0).sum(1)
        return np.where(n[:, None] > 0, pts / np.maximum(n, 1)[:, None], np.nan)

    sh, hip = mid(5, 6), mid(11, 12)
    vec = sh - hip
    ok = np.isfinite(vec).all(1)
    torso = float(np.percentile(np.linalg.norm(vec[ok], axis=1), 75)) or 1.0
    angle = np.degrees(np.arctan2(np.abs(vec[:, 0]), -vec[:, 1])) / 90.0
    hy = hip[:, 1] / torso
    asp = np.array([np.log((np.ptp(t[f, vis[f], 0]) + 1) / (np.ptp(t[f, vis[f], 1]) + 1)) if vis[f].sum() > 1 else np.nan
                    for f in range(len(t))])
    idx = np.where(ok)[0]
    speed = np.gradient(np.interp(np.arange(len(t)), idx, hy[idx])) * clip["fps"]
    chans = []
    for c in (angle, hy - np.nanmedian(hy[ok]), asp, np.clip(speed, -5, 5)):
        c = np.interp(np.arange(len(t)), idx, np.nan_to_num(c[idx]))[idx[0]:idx[-1] + 1]
        chans.append(np.interp(np.linspace(0, len(c) - 1, STEPS), np.arange(len(c)), c))
    return np.stack(chans).astype(np.float32)


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.f = torch.nn.Sequential(
            torch.nn.Conv1d(4, 16, 5, padding=2), torch.nn.ReLU(), torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(16, 32, 5, padding=2), torch.nn.ReLU(), torch.nn.AdaptiveMaxPool1d(1),
            torch.nn.Flatten(), torch.nn.Dropout(0.3), torch.nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x).squeeze(-1)


def train_cnn(x: np.ndarray, y: np.ndarray, seed: int) -> Net:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net, opt = Net(), None
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    pos_w = torch.tensor(float((y == 0).sum() / max(1, (y == 1).sum())))
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    for _ in range(EPOCHS):
        net.train()
        for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // 32)):
            xb = xt[b] + 0.02 * torch.randn_like(xt[b])
            shift = int(rng.integers(-3, 4))
            xb = torch.roll(xb, shift, dims=-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xb), yt[b], pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def cnn_scores(nets: list[Net], x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return np.mean([torch.sigmoid(n(torch.from_numpy(x))).numpy() for n in nets], axis=0)


def recall_at(scores_pos: np.ndarray, scores_neg: np.ndarray, budget: float = BUDGET) -> tuple[float, float]:
    t = float(np.quantile(scores_neg, 1 - budget))
    return float((scores_pos > t).mean()), t


def load(folders) -> list[dict]:
    return [json.loads(f.read_text()) for d in folders for f in sorted(Path(d).glob("*.json"))]


def main() -> None:
    cfg = load_pose_rules_config()
    with open("cache/distress/clips/manifest.csv", newline="") as fh:
        subject = {r["clip"]: f"{r['source']}_{r['subject']}" for r in csv.DictReader(fh)}
    clips = load(OLD) + load([LE2I])
    groups = np.array([subject.get(c["path"], f"le2i_{c.get('subject')}") for c in clips])
    seqs = [sequence(c, cfg) for c in clips]
    feats = [clip_features(c, cfg) for c in clips]
    keep = [i for i in range(len(clips)) if seqs[i] is not None and feats[i]]
    y = np.array([clips[i]["label"] for i in keep])
    g = groups[keep]
    X = np.stack([seqs[i] for i in keep])
    oof_rf, oof_cnn = np.zeros(len(keep)), np.zeros(len(keep))
    for grp in np.unique(g):
        te, tr = np.where(g == grp)[0], np.where(g != grp)[0]
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42)
        rf.fit(np.stack([feats[keep[i]][0] for i in tr]), y[tr])
        oof_rf[te] = [clip_score(rf, clips[keep[i]], cfg) for i in te]
        oof_cnn[te] = cnn_scores([train_cnn(X[tr], y[tr], s) for s in SEEDS], X[te])
        print(grp, len(te), flush=True)
    avg = (oof_rf + oof_cnn) / 2
    res = {"data_source": "UR Fall + GMDCSA24 + Le2i keypoint clips, leave-one-group-out", "n": int(len(y)), "falls": int(y.sum()),
           "budget": BUDGET}
    for name, s in (("forest", oof_rf), ("cnn", oof_cnn), ("average", avg)):
        r, t = recall_at(s[y == 1], s[y == 0])
        res[name] = {"recall_at_5pct": r, "threshold": t, "auc": float(roc_auc_score(y, s))}
    base = res["forest"]
    ok = {n: res[n]["recall_at_5pct"] - base["recall_at_5pct"] >= 0.10 and res[n]["auc"] >= base["auc"] - 0.02
          for n in ("cnn", "average")}
    res["step1_passes"] = ok
    res["decision"] = "run CAUCAFall check once" if any(ok.values()) else "keep the live forest"
    Path("outputs/results/fall_sequence_model.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

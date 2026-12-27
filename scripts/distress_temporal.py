"""Small temporal model for `calling for help`, against the plain rule (EXPERIMENTS.md D1). Tuning clips only, CPU.

    python scripts/distress_temporal.py            # writes outputs/distress/temporal_help.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distress_tune import MEVA, TUNE, load, longest  # noqa: E402
from src.person.signs import Settings  # noqa: E402

RATE, STEPS, JOINTS = 10, 20, (0, 5, 6, 7, 8, 9, 10)  # 2 s at 10 frames a second


def windows(path: Path) -> np.ndarray:
    """[n, channels, STEPS]: joint positions about the shoulders in torso lengths, and whether each was seen."""
    clip, out = load(path), []
    fps = float(clip["fps"])
    at = np.round(np.arange(0, clip["boxes"].shape[1], fps / RATE)).astype(int)
    at = at[at < clip["boxes"].shape[1]]
    for k, b in zip(clip["tracks"].astype(np.float32), clip["boxes"]):
        k, b = k[at], b[at]
        here = np.isfinite(b).all(1)
        seen = k[..., 2] >= 0.3
        with np.errstate(all="ignore"):
            middle = np.nanmean(np.where(seen[:, [5, 6], None], k[:, [5, 6], :2], np.nan), 1)
        size = 0.3 * (b[:, 3] - b[:, 1])
        x = np.where(seen[..., None], (k[..., :2] - middle[:, None]) / size[:, None, None], 0.0)[:, list(JOINTS)]
        x = np.clip(np.nan_to_num(x), -4, 4)
        full = np.concatenate([x.reshape(len(at), -1), seen[:, list(JOINTS)].astype(np.float32)], 1)
        out += [full[i:i + STEPS].T for i in range(0, len(at) - STEPS + 1, 5) if here[i:i + STEPS].mean() >= 0.8]
    return np.array(out, np.float32).reshape(-1, 3 * len(JOINTS), STEPS)


def fit(x: np.ndarray, y: np.ndarray, seed: int):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv1d(x.shape[1], 24, 5, padding=2), nn.ReLU(), nn.Dropout(0.3), nn.Conv1d(24, 24, 5, padding=2),
                        nn.ReLU(), nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y == 0).sum() / max((y == 1).sum(), 1))))
    tx, ty = torch.tensor(x), torch.tensor(y, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(40):
        for b in np.array_split(rng.permutation(len(x)), max(1, len(x) // 128)):
            opt.zero_grad()
            loss(net(tx[b])[:, 0], ty[b]).backward()
            opt.step()
    net.eval()
    return lambda v: np.zeros(0) if not len(v) else torch.sigmoid(net(torch.tensor(v))[:, 0]).detach().numpy()


def main() -> None:
    import torch

    torch.set_num_threads(4)
    files = sorted((TUNE / "mcad").glob("*.npz"))
    normal = [f for d in MEVA for f in sorted(d.glob("*.npz"))]
    with ProcessPoolExecutor(5) as pool:
        x, mx = list(pool.map(windows, files)), list(pool.map(windows, normal))
        rule = [r["best"]["help"] for r in pool.map(longest, [(f, Settings()) for f in files])]
    wave = np.array(["_A02_" in f.stem for f in files])
    person = np.array([int(f.stem[2:6]) for f in files])
    score, folds = np.zeros(len(files)), np.array_split(np.unique(person), 5)
    meva = []
    for n, out in enumerate(folds):
        train = ~np.isin(person, out)
        tx = np.concatenate([x[i] for i in np.flatnonzero(train)])
        ty = np.concatenate([np.full(len(x[i]), wave[i]) for i in np.flatnonzero(train)])
        model = fit(tx, ty, n)
        for i in np.flatnonzero(~train):
            score[i] = model(x[i]).max(initial=0.0)
        meva.append([model(v) for v in mx])
    limit = float(np.quantile(score[~wave], 0.95, method="higher")) + 1e-6
    rule = np.array(rule)
    hours = sum(np.load(f)["tracks"].shape[1] / float(np.load(f)["fps"]) for f in normal) / 3600
    result = {"data_source": "MCAD tuning people and cameras; MEVA train and dev2 tracks (tuning)", "clips": len(files),
              "waving": int(wave.sum()), "model": {"threshold": limit, "caught": float((score[wave] >= limit).mean()),
              "false_clips": float((score[~wave] >= limit).mean()),
              "meva_windows_over_an_hour": float(np.mean([sum((v >= limit).sum() for v in m) for m in meva]) / hours)},
              "rule_2s": {"caught": float((rule[wave] >= 2).mean()), "false_clips": float((rule[~wave] >= 2).mean())}}
    (ROOT / "outputs/distress/temporal_help.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

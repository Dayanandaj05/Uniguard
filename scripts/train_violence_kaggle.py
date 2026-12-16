"""BiLSTM (mean / attn / cata) on cached RWF-2000 features. Train + our validation only; test split never loaded."""
import argparse, copy, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import (roc_auc_score, precision_recall_curve, accuracy_score,
                             precision_score, recall_score, f1_score)

class Head(nn.Module):
    """variant: mean = mean pooling | attn = additive attention | cata = attention + motion-energy context
    (cata is OUR interpretation of P1's CATA, built from its abstract only)."""
    def __init__(s, variant, d_in=1280, h=128, drop=0.4):
        super().__init__()
        s.variant, s.drop = variant, nn.Dropout(drop)
        s.lstm = nn.LSTM(d_in, h, batch_first=True, bidirectional=True)
        s.W, s.v = nn.Linear(2 * h, 64), nn.Linear(64, 1, bias=False)
        if variant == "cata":
            s.emb = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
            s.U = nn.Linear(32, 64, bias=False)
        s.out = nn.Linear(2 * h, 1)
    def forward(s, x, m):
        o, _ = s.lstm(s.drop(x))
        if s.variant == "mean":
            return s.out(s.drop(o.mean(1))).squeeze(-1), None
        e = s.W(o)
        if s.variant == "cata":
            e = e + s.U(s.emb(m.unsqueeze(-1)))
        a = torch.softmax(s.v(torch.tanh(e)).squeeze(-1), dim=1)
        return s.out(s.drop((a.unsqueeze(-1) * o).sum(1))).squeeze(-1), a

@torch.no_grad()
def predict(model, X, M, bs=128):
    model.eval(); p = []
    for i in range(0, len(X), bs):
        p.append(torch.sigmoid(model(X[i:i + bs], M[i:i + bs])[0]))
    return torch.cat(p).numpy()

def best_thr(y, s):  # threshold = max F1, chosen on VALIDATION only
    pr, rc, th = precision_recall_curve(y, s)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[int(np.argmax(f1[:-1]))])

def metrics(y, s, thr):
    p = (s >= thr).astype(int)
    return dict(acc=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0),
                auc=roc_auc_score(y, s), threshold=thr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/uniguard_out")
    ap.add_argument("--variants", nargs="+", default=["mean", "attn", "cata"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--use_flip", action="store_true", help="add horizontally flipped train features")
    a = ap.parse_args()
    O = Path(a.out); (O / "ckpt").mkdir(exist_ok=True); (O / "results").mkdir(exist_ok=True)

    z = np.load(O / "rwf_features" / "train.npz")        # official train only; test.npz is never opened
    paths = [str(p) for p in z["paths"]]
    sp = pd.read_csv(O / "splits" / "rwf_split.csv").set_index("path")["split"]
    split = np.array([sp[p] for p in paths])
    tr, va = split == "train", split == "val"
    assert tr.sum() + va.sum() == len(paths), "unexpected split labels"
    X, M, y = z["feats"].astype(np.float32), z["motion"].astype(np.float32), z["labels"].astype(np.float32)
    mu, sd = float(M[tr].mean()), float(M[tr].std() + 1e-8)   # motion normaliser, TRAIN stats only
    M = (M - mu) / sd
    Xtr, Mtr, ytr = X[tr], M[tr], y[tr]
    if a.use_flip and "feats_flip" in z.files:
        Xtr = np.concatenate([Xtr, z["feats_flip"].astype(np.float32)[tr]])
        Mtr, ytr = np.concatenate([Mtr, Mtr]), np.concatenate([ytr, ytr])
    Xtr, Mtr, ytr_t = map(torch.from_numpy, (Xtr, Mtr, ytr))
    Xva, Mva, yva = torch.from_numpy(X[va]), torch.from_numpy(M[va]), y[va]
    print(f"train {len(Xtr)} | val {len(Xva)} | motion mu/sd {mu:.4f}/{sd:.4f}", flush=True)
    pw = torch.tensor((ytr == 0).sum() / (ytr == 1).sum(), dtype=torch.float32)

    for variant in a.variants:
        for seed in a.seeds:
            t0 = time.time(); torch.manual_seed(seed); np.random.seed(seed)
            model = Head(variant); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
            lossf, g = nn.BCEWithLogitsLoss(pos_weight=pw), torch.Generator().manual_seed(seed)
            best, bad, hist, best_state, best_ep = -1.0, 0, [], None, 0
            for ep in range(1, a.epochs + 1):
                model.train(); perm = torch.randperm(len(Xtr), generator=g); tl = 0.0
                for i in range(0, len(perm), a.bs):
                    idx = perm[i:i + a.bs]
                    loss = lossf(model(Xtr[idx], Mtr[idx])[0], ytr_t[idx])
                    opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(idx)
                auc = roc_auc_score(yva, predict(model, Xva, Mva))
                hist.append(dict(epoch=ep, train_loss=tl / len(perm), val_auc=float(auc)))
                if auc > best: best, bad, best_state, best_ep = auc, 0, copy.deepcopy(model.state_dict()), ep
                else:
                    bad += 1
                    if bad >= a.patience: break
            model.load_state_dict(best_state)
            pv = predict(model, Xva, Mva); thr = best_thr(yva, pv)
            res = dict(data_source="rwf2000_real", variant=variant, seed=seed, best_epoch=best_ep,
                       params=sum(p.numel() for p in model.parameters()), val=metrics(yva, pv, thr),
                       motion_mu=mu, motion_sd=sd, use_flip=a.use_flip, history=hist, sec=time.time() - t0)
            json.dump(res, open(O / "results" / f"e1_{variant}_seed{seed}.json", "w"), indent=2)
            torch.save(best_state, O / "ckpt" / f"{variant}_seed{seed}.pt")
            pd.DataFrame(dict(path=np.array(paths)[va], label=yva.astype(int), score=pv)).to_csv(
                O / "results" / f"preds_val_{variant}_seed{seed}.csv", index=False)
            print(f"{variant} seed{seed}: val AUC {res['val']['auc']:.4f} acc {res['val']['acc']:.4f} "
                  f"F1 {res['val']['f1']:.4f} best_ep {best_ep} ({res['sec']:.0f}s)", flush=True)

if __name__ == "__main__":
    main()

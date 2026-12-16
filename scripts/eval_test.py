"""Frozen TEST evaluation of the RWF-2000 BiLSTM variants. Run ONCE, after every choice is frozen.
Thresholds come from validation only. Outputs go to outputs/results/."""
import argparse, datetime, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import binomtest, pearsonr
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_violence_kaggle import Head  # identical architecture to training

def thr_balacc(y, s):  # threshold maximising balanced accuracy (validation data only)
    fpr, tpr, th = roc_curve(y, s)
    return float(th[int(np.argmax((tpr + 1 - fpr) / 2))])

def met(y, s, thr):
    p = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

@torch.no_grad()
def run(model, X, M, bs=128):
    model.eval(); sc, at = [], []
    for i in range(0, len(X), bs):
        lo, a = model(X[i:i + bs], M[i:i + bs])
        sc.append(torch.sigmoid(lo))
        if a is not None: at.append(a)
    return torch.cat(sc).numpy(), (torch.cat(at).numpy() if at else None)

def boot_ci(y, s, thr, groups, n=1000, seed=0):
    """Cluster bootstrap: resample SOURCE-VIDEO groups, not clips (clips of one video are correlated)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    aucs, accs = [], []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        yy, ss = y[take], s[take]
        if yy.min() == yy.max(): continue
        aucs.append(roc_auc_score(yy, ss)); accs.append(((ss >= thr) == yy).mean())
    f = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(auc_ci95=f(aucs), acc_ci95=f(accs))

def mcnemar(y, s1, t1, s2, t2):
    c1, c2 = ((s1 >= t1).astype(int) == y), ((s2 >= t2).astype(int) == y)
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return dict(only_first_correct=b, only_second_correct=c, p=p)

def deletion(model, X, M, att, base, k=3, draws=3, seed=0):
    """Mean score drop when the top-k attended frames (vs k random frames) are replaced by the clip-mean feature."""
    rng = np.random.default_rng(seed); mean = X.mean(1)
    def drop(idx):
        Xd = X.clone()
        for i in range(len(X)): Xd[i, torch.as_tensor(idx[i])] = mean[i]
        return float((base - run(model, Xd, M)[0]).mean())
    top = np.argsort(-att, axis=1)[:, :k]
    rnd = [drop(np.stack([rng.choice(X.shape[1], k, replace=False) for _ in range(len(X))])) for _ in range(draws)]
    return drop(top), float(np.mean(rnd))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/uniguard_out"); ap.add_argument("--res_out", default="outputs/results")
    ap.add_argument("--variants", nargs="+", default=["mean", "attn", "cata"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--hyperparameters_frozen", action="store_true")
    ap.add_argument("--allow_rerun", action="store_true"); ap.add_argument("--allow_flip", action="store_true")
    a = ap.parse_args()
    if not a.hyperparameters_frozen:
        sys.exit("Refusing to touch the test set without --hyperparameters_frozen.")
    O, R = Path(a.out), Path(a.res_out); R.mkdir(parents=True, exist_ok=True)
    log = R / "test_access_log.csv"
    if log.exists() and not a.allow_rerun:
        sys.exit(f"Test set already used (see {log}). A rerun needs --allow_rerun and must be reported.")
    jsons = {(v, s): json.load(open(O / "results" / f"e1_{v}_seed{s}.json")) for v in a.variants for s in a.seeds}
    if not a.allow_flip and any(j["use_flip"] for j in jsons.values()):
        sys.exit("Flip-trained results found. Restore results_noflip/ and ckpt_noflip/ first.")
    sp = pd.read_csv(O / "splits" / "rwf_split.csv").set_index("path")

    # Consistency check on VALIDATION rows only (train.npz): each checkpoint must reproduce its saved val scores.
    zt = np.load(O / "rwf_features" / "train.npz"); tp = [str(p) for p in zt["paths"]]
    vmask = np.array([sp.loc[p, "split"] == "val" for p in tp])
    Xv = torch.from_numpy(zt["feats"].astype(np.float32)[vmask]); Mv = zt["motion"].astype(np.float32)[vmask]
    models, vcsv = {}, {}
    for (v, s), j in jsons.items():
        m = Head(v); m.load_state_dict(torch.load(O / "ckpt" / f"{v}_seed{s}.pt", map_location="cpu")); m.eval()
        vc = pd.read_csv(O / "results" / f"preds_val_{v}_seed{s}.csv")
        assert list(vc.path) == list(np.array(tp)[vmask]), "val path order mismatch"
        sv, _ = run(m, Xv, torch.from_numpy((Mv - j["motion_mu"]) / j["motion_sd"]))
        assert np.abs(sv - vc.score.values).max() < 1e-3, f"checkpoint/results mismatch: {v} seed {s}"
        models[(v, s)], vcsv[(v, s)] = m, vc
    print("checkpoint/validation consistency OK for", len(models), "models")

    with open(log, "a") as f:   # audit trail, written BEFORE the test file is opened
        f.write(f"{datetime.datetime.now().isoformat()},{' '.join(a.variants)},{' '.join(map(str, a.seeds))},rerun={a.allow_rerun}\n")
    z = np.load(O / "rwf_features" / "test.npz"); paths = [str(p) for p in z["paths"]]
    assert all(sp.loc[p, "split"] == "test" for p in paths)
    X0, M0, y = z["feats"].astype(np.float32), z["motion"].astype(np.float32), z["labels"].astype(int)
    groups = np.array([sp.loc[p, "group"] for p in paths]); Xt = torch.from_numpy(X0)
    print(f"test clips: {len(y)} (Fight {int(y.sum())})")

    rows, S, T1, A = [], {}, {}, {}
    for (v, s), j in jsons.items():
        sc, at = run(models[(v, s)], Xt, torch.from_numpy((M0 - j["motion_mu"]) / j["motion_sd"]))
        t1 = j["val"]["threshold"]; t2 = thr_balacc(vcsv[(v, s)].label.values, vcsv[(v, s)].score.values)
        S[(v, s)], T1[(v, s)], A[(v, s)] = sc, t1, at
        pd.DataFrame(dict(path=paths, label=y, score=sc)).to_csv(R / f"preds_test_{v}_seed{s}.csv", index=False)
        for op, t in (("maxF1", t1), ("balacc", t2)):
            rows.append(dict(variant=v, seed=s, op=op, thr=t, auc=roc_auc_score(y, sc), **met(y, sc, t)))
    df = pd.DataFrame(rows); df.to_csv(R / "e1_test_per_seed.csv", index=False)
    agg = df.groupby(["variant", "op"])[["auc", "acc", "precision", "recall", "f1"]].agg(["mean", "std"]).round(4)
    agg.to_csv(R / "e1_test_table.csv")

    ens = {v: np.mean([S[(v, s)] for s in a.seeds], axis=0) for v in a.variants}    # 3-seed average score
    ens_t = {v: float(np.mean([T1[(v, s)] for s in a.seeds])) for v in a.variants}  # mean of val max-F1 thresholds
    ci = {v: dict(auc=float(roc_auc_score(y, ens[v])), acc=float(((ens[v] >= ens_t[v]) == y).mean()),
                  **boot_ci(y, ens[v], ens_t[v], groups)) for v in a.variants}
    pairs = [(p, q) for i, p in enumerate(a.variants) for q in a.variants[i + 1:]]
    mc = {f"{p}_vs_{q}": mcnemar(y, ens[p], ens_t[p], ens[q], ens_t[q]) for p, q in pairs}

    val_auc = {v: float(np.mean([jsons[(v, s)]["val"]["auc"] for s in a.seeds])) for v in a.variants}
    best_v = max(val_auc, key=val_auc.get)   # pre-declared rule: best mean VALIDATION AUC
    fl = pd.DataFrame(dict(path=paths, label=y, score=ens[best_v], mean_motion=M0.mean(1), group=groups))
    pd.concat([fl[fl.label == 0].nlargest(10, "score").assign(kind="false_positive"),
               fl[fl.label == 1].nsmallest(10, "score").assign(kind="false_negative")]).to_csv(R / "failure_cases.csv", index=False)

    att, sel = {}, torch.from_numpy(y == 1)
    for v in [x for x in a.variants if x != "mean"]:
        for s in a.seeds:
            j, at = jsons[(v, s)], A[(v, s)]
            Mt = torch.from_numpy((M0 - j["motion_mu"]) / j["motion_sd"])
            cors = [pearsonr(at[i], M0[i])[0] for i in range(len(y)) if at[i].std() > 0 and M0[i].std() > 0]
            dt, dr = deletion(models[(v, s)], Xt[sel], Mt[sel], at[sel.numpy()], S[(v, s)][sel.numpy()], seed=s)
            att[f"{v}_seed{s}"] = dict(mean_corr_attn_vs_motion=float(np.mean(cors)), drop_top3=dt, drop_random3=dr)

    out = dict(data_source="rwf2000_real", split="official_val_as_test", n_test=int(len(y)),
               best_variant_by_val_auc=best_v, val_auc_mean=val_auc, ensemble_ci=ci, mcnemar=mc, attention=att,
               note="ensemble = mean score over seeds, threshold = mean of per-seed validation max-F1 thresholds; "
                    "CIs are cluster bootstrap over source-video groups; McNemar ignores group correlation; "
                    "deletion test uses Fight clips only")
    json.dump(out, open(R / "e1_test_summary.json", "w"), indent=2)
    print(agg.to_string()); print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()

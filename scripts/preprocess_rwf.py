"""RWF-2000 -> group-aware split + cached MobileNetV2 features + motion energy.
Official train is carved ~15% into our validation BY SOURCE-VIDEO GROUP.
Official val folder is the TEST set. Never writes inside data_root."""
import argparse, csv, json, re, sys, time
from pathlib import Path
import cv2, numpy as np, torch, torchvision
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

T, SIZE = 16, 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def group_id(stem):  # strip the final _<digits>: clips cut from one source video share a group
    return re.sub(r"_\d+$", "", stem)

def scan(root):
    rows = []
    for off in ("train", "val"):
        for cls, lab in (("NonFight", 0), ("Fight", 1)):
            d = root / off / cls
            assert d.is_dir(), f"missing folder {d}"
            for p in sorted(d.glob("*.avi")):
                rows.append(dict(path=p.relative_to(root).as_posix(), label=lab,
                                 group=group_id(p.stem), official=off))
    return rows

def load_clip(path):
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    n = len(frames)
    if n == 0: raise ValueError("no frames decoded")
    idx = (np.linspace(0, n - 1, T).round().astype(int) if n >= T
           else np.array(list(range(n)) + [n - 1] * (T - n)))  # pad short clips with last frame
    return np.stack([cv2.cvtColor(cv2.resize(frames[i], (SIZE, SIZE)), cv2.COLOR_BGR2RGB) for i in idx])

def motion_energy(rgb):  # mean |diff| of consecutive grayscale frames /255; first value repeated -> length 16
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]).astype(np.float32)
    d = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2)) / 255.0
    return np.concatenate([d[:1], d]).astype(np.float32)

@torch.no_grad()
def embed(model, rgb, device):
    x = torch.from_numpy((rgb.astype(np.float32) / 255.0 - MEAN) / STD).permute(0, 3, 1, 2).to(device)
    f = torch.nn.functional.adaptive_avg_pool2d(model(x), 1).flatten(1)
    return f.float().cpu().numpy().astype(np.float16)

def extract(rows, root, model, device, flip, fails, desc):
    out = dict(feats=[], feats_flip=[], motion=[], keep=[])
    for r in tqdm(rows, desc=desc):
        try:
            rgb = load_clip(root / r["path"])
        except Exception as e:
            fails.append((r["path"], str(e))); continue
        out["feats"].append(embed(model, rgb, device))
        if flip: out["feats_flip"].append(embed(model, rgb[:, :, ::-1].copy(), device))
        out["motion"].append(motion_energy(rgb)); out["keep"].append(r)
    return out

def save_npz(path, o, flip):
    arr = dict(feats=np.stack(o["feats"]), motion=np.stack(o["motion"]),
               labels=np.array([r["label"] for r in o["keep"]]),
               paths=np.array([r["path"] for r in o["keep"]]))
    if flip: arr["feats_flip"] = np.stack(o["feats_flip"])
    np.savez(path, **arr)
    return {k: list(v.shape) for k, v in arr.items() if k != "paths"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--val_frac", type=float, default=0.15); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="first N clips per official split (quick test)")
    ap.add_argument("--dry_run", action="store_true", help="scan + group check + split only")
    a = ap.parse_args()
    root, out = Path(a.data_root).resolve(), Path(a.out).resolve()
    assert out != root and root not in out.parents, "output must not be inside data_root"
    for d in ("results", "splits", "rwf_features"): (out / d).mkdir(parents=True, exist_ok=True)

    rows = scan(root)
    match = np.mean([bool(re.search(r"_\d+$", Path(r["path"]).stem)) for r in rows])
    print(f"{len(rows)} clips; {match:.1%} filenames end in _<digits>")
    print("10 examples (filename -> group):")
    for r in rows[::max(1, len(rows) // 10)][:10]: print(f"  {Path(r['path']).name} -> {r['group']}")
    if match < 0.9: sys.exit("Group rule does not fit the filenames. Stopping; do not guess.")

    tr = [r for r in rows if r["official"] == "train"]; te = [r for r in rows if r["official"] == "val"]
    if a.limit: tr, te = tr[:a.limit], te[:a.limit]
    k = max(2, round(1 / a.val_frac))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=a.seed)
    _, vi = next(sgkf.split(tr, [r["label"] for r in tr], [r["group"] for r in tr]))
    vi = set(vi.tolist())
    for i, r in enumerate(tr): r["split"] = "val" if i in vi else "train"
    for r in te: r["split"] = "test"

    g = lambda s: {r["group"] for r in tr + te if r["split"] == s}
    ov_tv, ov_tt, ov_vt = len(g("train") & g("val")), len(g("train") & g("test")), len(g("val") & g("test"))
    print(f"group overlap  train/val: {ov_tv} | train/test: {ov_tt} | val/test: {ov_vt}")
    assert ov_tv == 0, "LEAKAGE between our train and validation"
    if ov_tt: print("WARNING: official train and val share source groups; report this in limitations.")
    counts = {s: {c: sum(1 for r in tr + te if r["split"] == s and r["label"] == c) for c in (0, 1)}
              for s in ("train", "val", "test")}
    print("counts (0=NonFight,1=Fight):", counts)
    if a.dry_run: return

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1).features.eval().to(device)
    fails, t0 = [], time.time()
    o_tr = extract(tr, root, model, device, True, fails, "official-train (train+val)")
    o_te = extract(te, root, model, device, False, fails, "test")
    shapes = {"train_npz": save_npz(out / "rwf_features" / "train.npz", o_tr, True),
              "test_npz": save_npz(out / "rwf_features" / "test.npz", o_te, False)}
    kept = o_tr["keep"] + o_te["keep"]
    with open(out / "splits" / "rwf_split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "group", "split"], extrasaction="ignore")
        w.writeheader(); w.writerows(kept)
    with open(out / "results" / "rwf_decode_failures.csv", "w", newline="") as f:
        csv.writer(f).writerows([("path", "error"), *fails])
    summary = dict(data_source="rwf2000_real", seed=a.seed, val_frac=a.val_frac, device=device,
                   counts_before_decode_failures=counts, group_overlap=dict(train_val=ov_tv, train_test=ov_tt, val_test=ov_vt),
                   decode_failures=len(fails), shapes=shapes, sec_per_clip=(time.time() - t0) / max(1, len(kept)))
    json.dump(summary, open(out / "results" / "rwf_split_summary.json", "w"), indent=2)
    json.dump(counts, open(out / "results" / "rwf_counts.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

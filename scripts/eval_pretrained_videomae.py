"""Score RWF-2000 clips with a pretrained VideoMAE Fight/NonFight checkpoint (inference only).
Scores our carved validation rows and the official-val-as-test rows from rwf_split.csv.
Writes path,label,score CSVs in the same format as our own models. Never trains, never tunes a threshold."""
import argparse, glob, json, os, re, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch

def read_frames(path, n):
    """n uniformly sampled RGB frames; short clips are padded by repeating the last frame."""
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    k = len(frames)
    if k == 0: raise ValueError("no frames decoded")
    idx = (np.linspace(0, k - 1, n).round().astype(int) if k >= n
           else np.array(list(range(k)) + [k - 1] * (n - k)))
    return [cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in idx]

def find_data_root(base="/kaggle/input"):
    """The one folder under base that directly contains train/Fight and val/. Never guesses."""
    hits = glob.glob(os.path.join(glob.escape(str(base)), "**", "train", "Fight"), recursive=True)
    roots = sorted({Path(h).parent.parent for h in hits if (Path(h).parent.parent / "val").is_dir()})
    if len(roots) != 1:
        raise SystemExit(f"Expected one dataset root under {base}, found {len(roots)}: "
                         f"{[str(r) for r in roots]}. Attach the dataset or pass --data_root.")
    return roots[0]

def run_tag(model_id, limit):
    """Filename tag; limited (smoke test) runs are marked so they cannot pass for a full run."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id)
    return f"{safe}_limit{limit}" if limit else safe

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--data_root", help="folder with train/ and val/; found under /kaggle/input if omitted")
    ap.add_argument("--split_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="random sample of N clips per split (smoke test)")
    a = ap.parse_args()
    import transformers  # imported here so the helpers above are testable without it
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    root = Path(a.data_root) if a.data_root else find_data_root()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    print("data_root:", root)
    tag = run_tag(a.model_id, a.limit)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = VideoMAEForVideoClassification.from_pretrained(a.model_id).to(device).eval()
    proc = VideoMAEImageProcessor.from_pretrained(a.model_id)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    fight = [i for i, n in id2label.items() if n.strip().lower() == "fight"]
    print("id2label:", id2label, "| num_frames:", model.config.num_frames, "| device:", device)
    if len(id2label) != 2 or len(fight) != 1:
        raise SystemExit("Cannot tell which output is Fight. Stopping; do not guess.")
    fi, nf = fight[0], model.config.num_frames

    df = pd.read_csv(a.split_csv)
    info = dict(data_source="rwf2000_real", model_id=a.model_id, device=device, id2label=id2label, fight_index=fi,
                num_frames=nf, limit=a.limit, transformers=transformers.__version__, torch=torch.__version__, splits={},
                warning="Training data of this checkpoint is UNDOCUMENTED. If it saw RWF-2000 train and/or val clips, "
                        "these scores are optimistic and this is a reference baseline, not a clean comparison.")
    for split in a.splits:
        d = df[df["split"] == split]
        if a.limit: d = d.sample(n=min(a.limit, len(d)), random_state=0)
        recs, rows, fails, t0 = list(d.itertuples(index=False)), [], [], time.time()
        for i in range(0, len(recs), a.batch_size):
            batch, vids = [], []
            for r in recs[i:i + a.batch_size]:
                try:
                    vids.append(read_frames(root / r.path, nf)); batch.append(r)
                except Exception as e:
                    fails.append((r.path, str(e)))
            if not vids: continue
            x = proc(vids, return_tensors="pt")["pixel_values"].to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                p = torch.softmax(model(pixel_values=x).logits.float(), dim=-1)[:, fi].cpu().numpy()
            rows += [(r.path, int(r.label), float(s)) for r, s in zip(batch, p)]
            print(f"{split}: {len(rows)}/{len(recs)}", end="\r", flush=True)
        pd.DataFrame(rows, columns=["path", "label", "score"]).to_csv(out / f"preds_{split}_{tag}.csv", index=False)
        pd.DataFrame(fails, columns=["path", "error"]).to_csv(out / f"decode_failures_{split}_{tag}.csv", index=False)
        if not rows:
            raise SystemExit(f"{split}: scored 0 clips ({len(fails)} failed). Check data_root ({root}) and split_csv.")
        info["splits"][split] = dict(n_scored=len(rows), n_failed=len(fails), sec_per_clip=(time.time() - t0) / max(1, len(rows)))
        print(f"\n{split}: scored {len(rows)}, failed {len(fails)}, {info['splits'][split]['sec_per_clip']:.2f} s/clip")
    json.dump(info, open(out / f"run_info_{tag}.json", "w"), indent=2)
    print(json.dumps(info, indent=2))

if __name__ == "__main__":
    main()

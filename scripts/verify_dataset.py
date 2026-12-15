# scripts/verify_dataset.py   usage: python scripts/verify_dataset.py data
import csv, sys, pathlib
import cv2
from tqdm import tqdm

root = pathlib.Path(sys.argv[1]).resolve()
out = pathlib.Path("outputs/results"); out.mkdir(parents=True, exist_ok=True)
VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

expected = {}
with open(root / "MANIFEST" / "manifest.csv", newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        p = r["path"].replace("\\", "/")
        if p.startswith("uniguard_data/"):
            p = p[len("uniguard_data/"):]
        expected[p] = int(r["Length"])

actual = {}
for p in root.rglob("*"):
    if p.is_file() and "MANIFEST" not in p.parts:
        actual[p.relative_to(root).as_posix()] = p.stat().st_size

missing = sorted(set(expected) - set(actual))
extra = sorted(set(actual) - set(expected))
bad_size = sorted(k for k in expected if k in actual and expected[k] != actual[k])
print(f"expected {len(expected)} | found {len(actual)} | missing {len(missing)} | "
      f"size mismatch {len(bad_size)} | extra {len(extra)}")

bad = []
vids = [k for k in actual if pathlib.Path(k).suffix.lower() in VIDEO]
for k in tqdm(vids, desc="opening videos"):
    cap = cv2.VideoCapture(str(root / k))
    ok, _ = cap.read()
    cap.release()
    if not ok:
        bad.append(k)

with open(out / "dataset_check.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["issue", "path"])
    for k in missing: w.writerow(["missing", k])
    for k in bad_size: w.writerow(["size_mismatch", k])
    for k in bad: w.writerow(["cannot_decode", k])
print(f"{len(vids)} videos checked, {len(bad)} failed. Report: {out/'dataset_check.csv'}")


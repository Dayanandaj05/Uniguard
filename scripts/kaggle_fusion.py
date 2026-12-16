"""Submit fusion_features.py to Kaggle and download the result to cache/kaggle_runs/<name>/."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_train import REPO_URL, kaggle

JOB = '''import pathlib, shutil, subprocess, sys
run = lambda *c, **k: subprocess.run(c, check=True, **k)
run(sys.executable, "-m", "pip", "install", "-q", "ultralytics", "deep-sort-realtime")
run("git", "clone", "--quiet", {repo!r}, "/kaggle/temp/repo")
run("git", "-C", "/kaggle/temp/repo", "checkout", "--quiet", {commit!r})
inp = pathlib.Path("/kaggle/input")
def one(pattern):
    hits = sorted(inp.rglob(pattern))
    assert len(hits) == 1, f"expected one {{pattern}}, found {{hits}}"
    return hits[0]
repo = pathlib.Path("/kaggle/temp/repo")
data = pathlib.Path("/kaggle/temp/run")
shutil.copytree(repo / "cache/uniguard_out/results", data / "results")
shutil.copytree(repo / "cache/uniguard_out/ckpt", data / "ckpt")
for sub, name in (("rwf_features", "train.npz"), ("splits", "rwf_split.csv")):
    (data / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(one(sub + "/" + name), data / sub / name)
roots = sorted({{p.parent.parent for p in inp.rglob("train/Fight") if (p.parent.parent / "val").is_dir()}})
assert len(roots) == 1, roots
distress = one("manifest.csv").parent
run(sys.executable, "scripts/fusion_features.py", "--rwf_root", str(roots[0]), "--run_dir", str(data),
    "--distress_dir", str(distress), "--out", "/kaggle/temp/out", cwd=repo)
shutil.make_archive("/kaggle/working/fusion_features", "zip", "/kaggle/temp/out")
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--user", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prep", required=True, help="preprocessing notebook, user/slug")
    ap.add_argument("--datasets", nargs="+", required=True, help="RWF and distress datasets, user/slug")
    a = ap.parse_args()
    dest = Path("cache/kaggle_runs") / a.name
    if dest.exists():
        raise SystemExit(f"{dest} exists; pick a new --name.")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    slug = f"uniguard-fusion-{a.name}"
    job = Path("cache/kaggle_jobs") / a.name
    job.mkdir(parents=True, exist_ok=True)
    (job / "run.py").write_text(JOB.format(repo=REPO_URL, commit=commit))
    (job / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{a.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": a.datasets, "competition_sources": [], "kernel_sources": [a.prep]}, indent=2))
    print(kaggle("kernels", "push", "-p", str(job), "--accelerator", "NvidiaTeslaT4"), flush=True)
    while True:
        time.sleep(60)
        status = kaggle("kernels", "status", f"{a.user}/{slug}").lower()
        print(status.strip(), flush=True)
        if "complete" in status or "error" in status or "cancel" in status:
            break
    dest.mkdir(parents=True)
    print(kaggle("kernels", "output", f"{a.user}/{slug}", "-p", str(dest)))
    if "complete" not in status:
        raise SystemExit(f"Job failed; log is in {dest}")


if __name__ == "__main__":
    main()

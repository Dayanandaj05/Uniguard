"""Run train_violence_kaggle.py on Kaggle and download the results.

The job clones the public repo (so push first), takes train.npz and rwf_split.csv from your
preprocessing notebook's output (never test.npz) and writes to a new folder cache/kaggle_runs/<name>/.

Example:
    python scripts/kaggle_train.py --user YOURNAME --source YOURNAME/unigaurd-mobilenetv2 \
        --name flip2 -- --variants attn --use_flip
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/Dayanandaj05/Uniguard.git"

JOB = '''import pathlib, shutil, subprocess, sys
run = lambda *c: subprocess.run(c, check=True)
run("git", "clone", "--quiet", {repo!r}, "/kaggle/temp/repo")
run("git", "-C", "/kaggle/temp/repo", "checkout", "--quiet", {commit!r})
out = pathlib.Path("/kaggle/working/run")
for sub, name in (("rwf_features", "train.npz"), ("splits", "rwf_split.csv")):
    hits = sorted(pathlib.Path("/kaggle/input").rglob(sub + "/" + name))
    assert len(hits) == 1, f"expected one {{name}}, found {{hits}}"
    (out / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(hits[0], out / sub / name)
run(sys.executable, "/kaggle/temp/repo/scripts/train_violence_kaggle.py", "--out", str(out), *{args!r})
shutil.rmtree(out / "rwf_features")
'''


def build_job(folder: Path, user: str, name: str, source: str, commit: str,
              train_args: list[str], gpu: bool) -> str:
    """Write run.py and kernel-metadata.json; return the kernel id."""
    slug = f"uniguard-train-{name}".lower().replace("_", "-")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.py").write_text(JOB.format(repo=REPO_URL, commit=commit, args=train_args))
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [source]}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return meta["id"]


def kaggle(*args: str) -> str:
    exe = Path(sys.executable).with_name("kaggle")
    return subprocess.run([str(exe), *args], check=True, capture_output=True, text=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--user", required=True)
    ap.add_argument("--source", required=True, help="preprocessing notebook, as user/slug")
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpu", action="store_true", help="uses weekly GPU quota; CPU is enough for the BiLSTM")
    ap.add_argument("train_args", nargs="*", help="passed to train_violence_kaggle.py after --")
    a = ap.parse_args()
    dest = Path("cache/kaggle_runs") / a.name
    if dest.exists():
        raise SystemExit(f"{dest} exists; pick a new --name.")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    job = Path("cache/kaggle_jobs") / a.name
    kernel = build_job(job, a.user, a.name, a.source, commit, a.train_args, a.gpu)
    print(kaggle("kernels", "push", "-p", str(job)))
    while True:
        time.sleep(30)
        status = kaggle("kernels", "status", kernel).lower()
        print(status.strip(), flush=True)
        if "complete" in status:
            break
        if "error" in status or "cancel" in status:
            raise SystemExit(f"Job failed; see https://www.kaggle.com/code/{kernel}")
    dest.mkdir(parents=True)
    print(kaggle("kernels", "output", kernel, "-p", str(dest)))


if __name__ == "__main__":
    main()

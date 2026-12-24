"""Run one repo script on Kaggle (GPU, internet) and download its zipped output.

Example: python scripts/kaggle_job.py --user U --name kp-tuning -- scripts/action_keypoints.py --split tuning
The script must accept --out; the job passes it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_train import REPO_URL, kaggle

JOB = '''import shutil, subprocess, sys
run = lambda *c, **k: subprocess.run(c, check=True, **k)
run(sys.executable, "-m", "pip", "install", "-q", "ultralytics", "deep-sort-realtime")
run("git", "clone", "--quiet", {repo!r}, "/kaggle/temp/repo")
run("git", "-C", "/kaggle/temp/repo", "checkout", "--quiet", {commit!r})
run(sys.executable, *{cmd!r}, "--out", "/kaggle/temp/out", cwd="/kaggle/temp/repo")
shutil.make_archive("/kaggle/working/out", "zip", "/kaggle/temp/out")
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--user", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--datasets", nargs="*", default=[], help="Kaggle datasets to attach")
    ap.add_argument("--kernels", nargs="*", default=[], help="notebooks whose output to attach")
    ap.add_argument("--cpu", action="store_true", help="no GPU (jobs that only copy or decode files; avoids the GPU session limit)")
    ap.add_argument("cmd", nargs="+", help="script and arguments, after --")
    a = ap.parse_args()
    dest = Path("cache/kaggle_runs") / a.name
    if dest.exists():
        raise SystemExit(f"{dest} exists; pick a new --name.")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    slug = f"uniguard-{a.name}"
    job = Path("cache/kaggle_jobs") / a.name
    job.mkdir(parents=True, exist_ok=True)
    (job / "run.py").write_text(JOB.format(repo=REPO_URL, commit=commit, cmd=a.cmd))
    (job / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{a.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": not a.cpu, "enable_internet": True,
        "dataset_sources": a.datasets, "competition_sources": [], "kernel_sources": a.kernels}, indent=2))
    while True:  # Kaggle allows two GPU batch sessions; wait for a free one
        try:
            reply = kaggle("kernels", "push", "-p", str(job), *(() if a.cpu else ("--accelerator", "NvidiaTeslaT4")))
        except subprocess.CalledProcessError as err:  # the CLI exits 1 for "both GPU sessions busy"
            reply = f"{err.stdout or ''}{err.stderr or ''}"
        print(reply.strip(), flush=True)
        if "push error" not in reply.lower():
            break
        if "maximum" not in reply.lower():
            raise SystemExit("Push failed.")
        time.sleep(600)
    while True:
        time.sleep(60)
        try:
            status = kaggle("kernels", "status", f"{a.user}/{slug}").lower()
        except subprocess.CalledProcessError:
            continue  # a network hiccup must not abandon a running job
        print(status.strip(), flush=True)
        if any(x in status for x in ("complete", "error", "cancel")):
            break
    dest.mkdir(parents=True)
    print(kaggle("kernels", "output", f"{a.user}/{slug}", "-p", str(dest)))
    if "complete" not in status:
        raise SystemExit(f"Job failed; log is in {dest}")


if __name__ == "__main__":
    main()

"""Unattended Kaggle queue: every 5 minutes poll, download finished outputs, push the next job whose parents are done.

    scripts/overnight_driver.sh            # starts this in the background (log: outputs/overnight/driver.log)

The queue is outputs/overnight/queue.json (re-read on every pass, so jobs can be appended while it runs). A job is pinned
to the commit written in it. A failed job is retried once with the same code, then marked failed. GPU hours used since the
driver first ran are capped. Before the violence test job, PREREG is written from the CV result, committed and pushed.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "overnight"
RUNS = ROOT / "cache" / "overnight" / "runs"
USER, REPO = "dayanandaj", "https://github.com/Dayanandaj05/Uniguard.git"
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
CAP_HOURS = 20.0

TEMPLATE = '''import subprocess, sys
run = lambda *c, **k: subprocess.run(c, check=True, **k)
run(sys.executable, "-m", "pip", "install", "-q", "ultralytics", "deep-sort-realtime")
run("git", "clone", "--quiet", {repo!r}, "/kaggle/temp/repo")
run("git", "-C", "/kaggle/temp/repo", "checkout", "--quiet", {commit!r})
run(sys.executable, *{cmd!r}, "--out", "/kaggle/working/out", cwd="/kaggle/temp/repo")
'''


def sh(*args: str, check: bool = True) -> str:
    r = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, timeout=3600)
    if check and r.returncode:
        raise RuntimeError(f"{' '.join(args[:4])}: {(r.stdout + r.stderr)[-500:]}")
    return r.stdout + r.stderr


def log(*a) -> None:
    print(time.strftime("%d %H:%M:%S"), *a, flush=True)


def quota_used() -> float:
    m = re.search(r"^GPU\s+([\d.]+)h", sh(KAGGLE, "quota"), re.M)
    return float(m.group(1))


def slug(job: dict) -> str:
    return f"uniguard-on-{job['name']}"


def push(job: dict) -> None:
    folder = ROOT / "cache" / "overnight" / "jobs" / job["name"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.py").write_text(TEMPLATE.format(repo=REPO, commit=job["commit"], cmd=job["cmd"]))
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{slug(job)}", "title": slug(job), "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": job.get("gpu", True), "enable_internet": True,
        "dataset_sources": job.get("datasets", []), "competition_sources": [],
        "kernel_sources": [f"{USER}/uniguard-on-{n}" for n in job.get("sources", [])]}, indent=2))
    extra = ["--accelerator", "NvidiaTeslaT4"] if job.get("gpu", True) else []
    reply = sh(KAGGLE, "kernels", "push", "-p", str(folder), *extra)
    log("push", job["name"], reply.strip()[-300:])
    if "error" in reply.lower():
        raise RuntimeError(reply[-300:])


def prereg(job: dict) -> str:
    """Freeze the violence models, threshold and preprocessing from the CV result; commit and push; return the commit."""
    branch = sh("git", "rev-parse", "--abbrev-ref", "HEAD").strip()
    if branch != "overnight-acc":  # e.g. demo-safe is checked out for a demo: wait, do not commit there
        raise RuntimeError(f"prereg waits: check out overnight-acc (now on {branch})")
    cv = json.loads(next((RUNS / "vcv").rglob("cv.json")).read_text())
    reg = {k: cv[k] for k in ("size", "head", "crop", "epochs", "threshold", "tta_flip", "oof_accuracy", "oof_auc",
                              "fold_accuracy", "model_id", "n")}
    (ROOT / "configs" / "prereg_violence.json").write_text(json.dumps(reg, indent=2))
    text = f"""# Pre-registration: RWF-2000 violence test (written by scripts/overnight/driver.py before the read)
Written {time.strftime('%Y-%m-%d %H:%M')} IST. Exactly one read of the official RWF-2000 `val` folder (400 clips) follows.

- PRIMARY: one model trained on all {cv['n']} official-train clips for {cv['epochs']} epochs (8-epoch cosine schedule).
- SECONDARY: mean probability of the 5 cross-validation fold models at the same epoch.
- Model: {cv['model_id']}, all layers fine-tuned, head `{cv['head']}`, person-union crop: {cv['crop']}.
- Preprocessing: 16 uniform frames of 32 cached frames, whole frame resized to 224x224, ImageNet normalisation; flip
  averaging: {cv['tta_flip']}.
- Threshold {cv['threshold']:.6f}: best accuracy on the out-of-fold scores (OOF accuracy {cv['oof_accuracy']:.4f}, AUC {cv['oof_auc']:.4f}).
- Reported whatever the result; no second attempt.
- Earlier reads of this test set (audit): 16 Dec BiLSTM heads, 16 Dec pretrained VideoMAE, 18 Dec frozen system (which
  included a VideoMAE-Base fine-tuned on our train split: AUC 0.990, accuracy 0.953), 20 Dec CATA + CLIP ensemble.
"""
    (ROOT / "docs" / "PREREG_overnight.md").write_text(text)
    (OUT / "PREREG.md").write_text(text)
    sh("git", "add", "configs/prereg_violence.json", "docs/PREREG_overnight.md")
    sh("git", "commit", "-m", "Pre-register the overnight violence test\n\nCo-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>",
       "--", "configs/prereg_violence.json", "docs/PREREG_overnight.md")
    sh("git", "push", "origin", "HEAD:overnight-acc")
    return sh("git", "rev-parse", "HEAD").strip()


def state(queue: list[dict], used: float) -> None:
    lines = [f"# Overnight state ({time.strftime('%d %b %H:%M')})",
             f"GPU hours used tonight: {used:.2f} of {CAP_HOURS}", "",
             "| job | status | kernel |", "|---|---|---|"]
    lines += [f"| {j['name']} | {j.get('status', 'waiting')} | {USER}/{slug(j)} |" for j in queue]
    lines += ["", "Resume the driver: `scripts/overnight_driver.sh` (it keeps finished and running jobs).",
              "Downloaded outputs: cache/overnight/runs/<job>/. Log: outputs/overnight/driver.log"]
    notes = OUT / "NOTES.md"
    if notes.exists():
        lines += ["", notes.read_text()]
    (OUT / "STATE.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    qfile, sfile = OUT / "queue.json", OUT / "status.json"
    saved = json.loads(sfile.read_text()) if sfile.exists() else {"jobs": {}, "baseline": quota_used()}
    while True:
        try:
            queue = json.loads(qfile.read_text())
            for j in queue:
                j.update(saved["jobs"].get(j["name"], {}))
            used = quota_used() - saved["baseline"]
            for j in [j for j in queue if j.get("status") == "running"]:
                s = sh(KAGGLE, "kernels", "status", f"{USER}/{slug(j)}").lower()
                if not any(x in s for x in ("complete", "error", "cancel")):
                    continue
                dest = RUNS / j["name"]
                shutil.rmtree(dest, ignore_errors=True)
                dest.mkdir(parents=True)
                sh(KAGGLE, "kernels", "output", f"{USER}/{slug(j)}", "-p", str(dest))
                if "complete" in s:
                    j["status"] = "done"
                elif j.get("tries", 1) < 2 and j["name"] != "vtest":
                    j.update(status="waiting", tries=j.get("tries", 1) + 1)
                else:
                    j["status"] = "failed"
                saved["jobs"][j["name"]] = {k: j[k] for k in ("status", "tries", "commit") if k in j}
                log(j["name"], s.strip()[-80:], "->", j["status"])
            done = {j["name"] for j in queue if j.get("status") == "done"}
            running = [j for j in queue if j.get("status") == "running"]
            for j in queue:
                if j.get("status", "waiting") != "waiting" or not set(j.get("after", [])) <= done:
                    continue
                gpu_running = sum(r.get("gpu", True) for r in running)
                reserved = sum(r["hours"] for r in running if r.get("gpu", True))
                if j.get("gpu", True) and (gpu_running >= 2 or used + reserved + j["hours"] > CAP_HOURS):
                    continue
                if j["name"] == "vtest" and "commit" not in saved["jobs"].get("vtest", {}):
                    j["commit"] = prereg(j)
                push(j)
                j["status"] = "running"
                running.append(j)
                saved["jobs"][j["name"]] = {k: j[k] for k in ("status", "tries", "commit") if k in j}
                sfile.write_text(json.dumps(saved, indent=1))
            sfile.write_text(json.dumps(saved, indent=1))
            state(queue, used)
        except Exception as exc:  # a network hiccup must not stop the queue
            log("pass failed:", repr(exc)[:600])
        time.sleep(300)


if __name__ == "__main__":
    sys.exit(main())

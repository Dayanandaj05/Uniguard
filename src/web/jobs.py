"""Review of an uploaded recording: the file pipeline in its own process, with progress and cancel.

One job at a time, and none while a camera is being watched, so a review can never slow the live view.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Sequence

from src.common.paths import redact_paths

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")
MAX_BYTES = 500_000_000
STAGES = ("tracking", "models_loaded", "scoring", "annotated_video", "evidence", "scene")
SCENE_ROW = ("CLIP + VideoMAE scene model", ROOT / "configs" / "demo_results_new.json")


def offline_scene_result() -> str | None:
    """The scene model's measured figures with their conditions, read from the results file."""
    model, path = SCENE_ROW
    row = next((r for r in json.loads(path.read_text())["rows"] if r["model"].startswith(model)), None)
    if row is None:
        return None
    return (f"Offline result of this scene model: {row['accuracy']:.1%} accuracy, {row['balanced_accuracy']:.1%} "
            f"balanced accuracy, {row['recall']:.1%} recall, telling normal from anomalous videos, on the "
            f"{row['dataset']} test list ({row['n']} videos), which had been used before. It is not a measurement "
            "of your recording.")


class Refused(Exception):
    """The job cannot start; the message says why, in plain words."""


@dataclass
class Job:
    id: str
    name: str
    folder: Path
    state: str = "running"  # running, done, failed, cancelled
    done_stages: int = 0
    stage_count: int = len(STAGES)
    stage: str = "tracking"
    error: str | None = None
    fraction: float = 0.0  # progress within the current stage
    scene_error: str | None = None
    started: float = field(default_factory=time.time)
    process: subprocess.Popen | None = None

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "state": self.state, "stage": self.stage,
                "done_stages": self.done_stages, "stage_count": self.stage_count, "error": self.error,
                "progress": round((self.done_stages + self.fraction) / self.stage_count, 3),
                "seconds": round(time.time() - self.started, 1) if self.state == "running" else None}


class ReviewJobs:
    def __init__(self, folder: str | Path, model_config: str, keep_days: float = 14.0) -> None:
        self.folder, self.model_config, self.keep_days = Path(folder), model_config, keep_days
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def clean(self, now: float | None = None) -> None:
        """Delete uploaded recordings and their results older than `keep_days`."""
        limit = (time.time() if now is None else now) - self.keep_days * 86400
        for folder in self.folder.glob("*"):
            job = self.jobs.get(folder.name)
            if folder.is_dir() and folder.stat().st_mtime < limit and (job is None or job.state != "running"):
                shutil.rmtree(folder, ignore_errors=True)
                self.jobs.pop(folder.name, None)

    def running(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.state == "running"), None)

    def command(self, video: Path, out: Path) -> list[str]:
        return [sys.executable, "-u", "scripts/run_pipeline.py", str(video), "--out", str(out),
                "--config", self.model_config]

    def scene_command(self, video: Path, out: Path) -> list[str] | None:
        """The whole-recording scene model, run after the pipeline."""
        return [sys.executable, "-u", "scripts/scene_review.py", str(video), "--out", str(out)]

    def start(self, name: str, data: BinaryIO, camera_busy: bool) -> Job:
        suffix = Path(name).suffix.lower()
        if camera_busy:
            raise Refused("A camera is being watched. Reviewing a recording now would slow it down. "
                          "Stop the camera, then start UniGuard without a source to review recordings.")
        if suffix not in SUFFIXES:
            raise Refused(f"Use a video file: {', '.join(SUFFIXES)}.")
        with self._lock:
            if self.running():
                raise Refused("A recording is already being reviewed. Wait for it, or cancel it first.")
            self.clean()
            job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
            folder = self.folder / job_id
            folder.mkdir(parents=True)
            video = folder / f"input{suffix}"  # the uploaded name is only ever shown, never used as a path
            size = 0
            with video.open("wb") as out:
                while chunk := data.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        break
                    out.write(chunk)
            if size > MAX_BYTES or size == 0:
                video.unlink()
                folder.rmdir()
                raise Refused("The file is empty." if size == 0 else "The file is larger than 500 MB.")
            job = Job(job_id, Path(name).name[:120], folder)
            self.jobs[job_id] = job
            self._launch(job, video)
        return job

    def _launch(self, job: Job, video: Path) -> None:
        threading.Thread(target=self._work, args=(job, video), daemon=True).start()

    def _run(self, job: Job, command: list[str], errors: Path) -> int:
        """One process of a job, in its own process group so that cancel reaches all of it."""
        env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "YOLO_OFFLINE": "true"}
        with errors.open("w") as log:
            with self._lock:
                if job.state == "cancelled":
                    return -1
                job.process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=log, text=True,
                                               env=env, start_new_session=True)
            for line in job.process.stdout:
                words = line.split()
                if words[:2] == ["STAGE", "done"] and words[2] in STAGES:
                    job.done_stages, job.fraction = STAGES.index(words[2]) + 1, 0.0
                    job.stage = STAGES[min(job.done_stages, len(STAGES) - 1)]
                elif words[:1] == ["PROGRESS"]:
                    job.fraction = min(float(words[1]), 0.99)
            return job.process.wait()

    @staticmethod
    def _message(errors: Path, fallback: str) -> str:
        lines = errors.read_text(errors="replace").splitlines() if errors.is_file() else []
        friendly = [ln[len("error: "):] for ln in lines if ln.startswith("error:")]
        return redact_paths(friendly[-1]) if friendly else fallback

    def _work(self, job: Job, video: Path) -> None:
        code = self._run(job, self.command(video, job.folder), job.folder / "error.log")
        if job.state == "cancelled":
            return
        if code != 0 or not (job.folder / "alerts.json").is_file():
            job.state = "failed"
            job.error = self._message(job.folder / "error.log",
                                      "This video could not be analysed. Try an MP4 or AVI that plays in a normal player.")
            return
        scene = self.scene_command(video, job.folder)
        if scene is not None:
            job.stage = "scene"
            if self._run(job, scene, job.folder / "scene_error.log") != 0 and job.state != "cancelled":
                job.scene_error = self._message(job.folder / "scene_error.log",
                                                "The scene model could not score this video.")
        if job.state != "cancelled":
            job.state, job.done_stages, job.fraction = "done", job.stage_count, 0.0

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None or job.state != "running":
            return False
        with self._lock:
            job.state = "cancelled"
            if job.process is not None:
                try:
                    os.killpg(job.process.pid, signal.SIGTERM)  # its own process group, started above
                except ProcessLookupError:
                    pass
        return True

    def cancel_all(self) -> None:
        for job_id in list(self.jobs):
            self.cancel(job_id)

    def result(self, job_id: str) -> dict[str, Any] | None:
        """Flagged moments of a finished job."""
        job = self.jobs.get(job_id)
        if job is None or job.state != "done":
            return None
        data = json.loads((job.folder / "alerts.json").read_text())
        fps = data["fps"]
        moments = []
        for n, a in enumerate(data["alerts"]):
            end = float(str(a["timestamp"]).split("+")[1].rstrip("s"))
            moments.append({"n": n, "module": a["module"], "level": "Watch" if a["module"] == "Suspicious activity"
                            else a["level"], "category": a["category"], "seconds": a.get("event_s", max(0.0, end - 5.0)),
                            "until": end, "reason": a["rule_fired"],
                            "files": {k: Path(a[p]).name for k, p in (("clip", "clip_path"), ("person", "crop_path"),
                                                                      ("heatmap", "heatmap_path")) if a.get(p)}})
        windows = [{"start": round(w["start_frame"] / fps, 2), "end": round(w["end_frame"] / fps, 2),
                    "level": w["level"], "violence": w["violence_score"], "fall": w["fall_score"],
                    "suspicious": w.get("suspicious_score", 0.0)} for w in data["windows"]]
        scene_file = job.folder / "scene.json"
        scene = json.loads(scene_file.read_text()) if scene_file.is_file() else None
        return {"scene": scene, "scene_error": job.scene_error, "scene_offline": offline_scene_result(),
                "moments": sorted(moments, key=lambda m: m["seconds"]), "windows": windows,
                "duration": round(data["num_frames"] / fps, 2), "has_video": (job.folder / "annotated.mp4").is_file()}

    def file(self, job_id: str, name: str, allowed: Sequence[str] = ("annotated.mp4",)) -> Path | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        evidence = {p.name for p in (job.folder / "evidence").glob("*")} if (job.folder / "evidence").is_dir() else set()
        if name in allowed:
            path = job.folder / name
        elif name in evidence:
            path = job.folder / "evidence" / name
        else:
            return None
        return path if path.is_file() else None

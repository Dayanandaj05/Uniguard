"""Check that this machine can run UniGuard: packages, weights, thresholds, and one end-to-end clip.

    python scripts/verify_install.py            # everything, including a 3 s synthetic clip through the pipeline
    python scripts/verify_install.py --quick    # skip the pipeline run
Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["torch", "torchvision", "ultralytics", "cv2", "deep_sort_realtime", "sklearn", "pandas", "numpy",
            "streamlit", "yaml", "joblib"]
FILES = {
    "weights/yolov8n-pose.pt": "person detector (downloaded automatically by ultralytics if missing)",
    "weights/cata_rwf.pt": "violence model (paper 1); copy from the private pack",
    "weights/person_crime.pt": "suspicious-activity model (paper 3) and its threshold; copy from the private pack",
    "cache/fall/fall_classifier.joblib": "fall classifier and its threshold (in git)",
    "configs/cata_thresholds.json": "violence thresholds (in git)",
    "configs/alert_presets.json": "strict / standard presets (in git)",
}
OPTIONAL = {"weights/videomae_finetuned.pt": "only needed for the optional VideoMAE confirmation / --high-accuracy",
            "configs/vit_cata.json": "fine-tuned CLIP for --violence-model vit (scripts/make_vit_config.py --model clip)",
            "weights/vit_cata_clip_b16_b2_s0.pt": "fine-tuned CLIP weights for --violence-model vit (3 seeds, s0 to s2)",
            "weights/cata_clip.pt": "CLIP-CATA heads for --violence-model ensemble (superseded; scripts/e9_clip_cata.py train)",
            "configs/clip_ensemble_thresholds.json": "thresholds for --violence-model ensemble (E11)",
            "weights/yolov8m-pose.pt": "larger pose model for --accurate-falls",
            "cache/fall/fall_classifier_v8m.joblib": "fall classifier for --accurate-falls (in git)"}


def check_packages(names: list[str] = PACKAGES) -> list[tuple[str, bool, str]]:
    out = []
    for n in names:
        try:
            importlib.import_module(n)
            out.append((f"package {n}", True, ""))
        except Exception as exc:
            out.append((f"package {n}", False, repr(exc)))
    return out


def check_files(root: Path = ROOT, files: dict[str, str] = FILES) -> list[tuple[str, bool, str]]:
    return [(f"file {f}", (root / f).is_file(), "" if (root / f).is_file() else f"missing: {why}") for f, why in files.items()]


def check_thresholds(root: Path = ROOT) -> list[tuple[str, bool, str]]:
    try:
        sys.path.insert(0, str(root))
        sys.path.insert(0, str(root / "scripts"))
        from run_pipeline import alert_config

        cfg = alert_config()
        preset = json.loads((root / "configs/alert_presets.json").read_text())
        ok = cfg.release_threshold < cfg.t1_potential <= cfg.t2_critical and preset["strict"]["violence_potential"] > preset["standard"]["violence_potential"]
        return [("thresholds consistent", ok, f"violence Potential {cfg.t1_potential:.3f}, Critical {cfg.t2_critical:.3f}")]
    except Exception as exc:
        return [("thresholds consistent", False, repr(exc))]


def check_pipeline(root: Path = ROOT) -> list[tuple[str, bool, str]]:
    import cv2
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "synthetic.mp4"
        w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
        for i in range(75):
            w.write(np.full((240, 320, 3), 60 + i, np.uint8))
        w.release()
        done = subprocess.run([sys.executable, "scripts/run_pipeline.py", str(video), "--out", str(Path(tmp) / "out")],
                              cwd=root, capture_output=True, text=True)
        ok = done.returncode == 0 and (Path(tmp) / "out" / "alerts.json").is_file()
        return [("pipeline runs on a synthetic clip", ok, "" if ok else done.stderr[-300:])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    results = check_packages() + check_files() + check_thresholds()
    for f, why in OPTIONAL.items():
        present = (ROOT / f).is_file()
        print(f"[{'ok' if present else 'optional, absent'}] file {f}: {why}")
    if not a.quick:
        results += check_pipeline()
    for name, ok, detail in results:
        print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")
    failed = [n for n, ok, _ in results if not ok]
    print("ALL CHECKS PASSED" if not failed else f"{len(failed)} CHECK(S) FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

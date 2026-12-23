"""Screenshot every operator screen and state at several sizes, for design review.

Uses the test stand-in camera (tests/web_fake.py) with a real frame and, when given, real evidence and a real
review folder, so no model has to run. Reports browser console errors.

    python scripts/ui_screens.py --out cache/build/ui --store cache/build/bench/store --review RUN_FOLDER \
        --frame VIDEO
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.live.store import IncidentStore
from src.web.jobs import Job
from tests.web_fake import Served

SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "phone": (390, 844)}


def fill(served: Served, source: Path | None) -> list[int]:
    """Copy one incident of each kind (with its evidence) from a real live store; make plain ones otherwise."""
    wanted = [("Suspicious activity", "Watch"), ("Distress", "Critical"), ("Violence", "Critical")]
    real = IncidentStore(source).recent(500) if source else []
    ids = []
    for module, level in wanted:
        row = next((r for r in real if r["module"] == module and r["evidence"]
                    and (IncidentStore(source).evidence_folder(r["id"])).is_dir()), None)
        if row is None:
            ids.append(served.add_incident(module, level, "fall" if module == "Distress" else module.lower()))
            continue
        new = served.store.add(**{k: v for k, v in row.items() if k != "id" and v is not None}
                               | {"status": "open", "level": level})
        shutil.copytree(IncidentStore(source).evidence_folder(row["id"]), served.store.evidence_folder(new))
        ids.append(new)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="cache/build/ui")
    ap.add_argument("--store", type=Path)
    ap.add_argument("--review", type=Path)
    ap.add_argument("--frame", type=Path)
    a = ap.parse_args()
    out = Path(a.out)
    shutil.rmtree(out / "state", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    served = Served(out / "state" / "live").start()
    review = Served(out / "state" / "review", camera=False).start()
    if a.frame:
        from ultralytics import YOLO

        cap = cv2.VideoCapture(str(a.frame))
        cap.set(cv2.CAP_PROP_POS_FRAMES, cap.get(cv2.CAP_PROP_FRAME_COUNT) // 2)
        picture = cap.read()[1]
        found = YOLO(str(ROOT / "weights" / "yolov8n-pose.pt"))(picture, device="cpu", verbose=False)[0]
        served.engine.latest = (0.0, picture)
        served.engine.latest_people = {str(i + 1): (box, kp) for i, (box, kp) in enumerate(
            zip(found.boxes.xyxy.tolist(), found.keypoints.data.numpy()))}
    for k in range(121):
        served.engine.history.append({"wall": time.monotonic() - 2.5 * (120 - k), "violence": 0.1 + 0.85 * np.exp(
            -((k - 100) / 6) ** 2), "fall": 0.05, "suspicious": 0.2 + 0.1 * np.sin(k / 9)})
    if a.review:
        folder = review.jobs.folder / "shown"
        shutil.copytree(a.review, folder)
        review.jobs.jobs["shown"] = Job("shown", "recording.mp4", folder, state="done")
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for size, (w, h) in SIZES.items():
            page = browser.new_page(viewport={"width": w, "height": h})
            page.on("console", lambda m: errors.append(f"{size}: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(f"{size}: {e}"))

            def shot(name: str, wait: float = 1.2) -> None:
                page.wait_for_timeout(wait * 1000)
                page.screenshot(path=str(out / f"{size}_{name}.png"), full_page=size == "phone")

            served.store.db.execute("DELETE FROM incidents")
            served.store.db.commit()
            served.show("LIVE", "Normal")
            page.goto(served.url)
            shot("monitor_normal_empty", 2)
            ids = fill(served, a.store)
            for name, state, level, incident in (
                    ("watch", "LIVE", "Watch", ids[0]), ("potential", "LIVE", "Potential", ids[1]),
                    ("critical", "LIVE", "Critical", ids[2]), ("delayed", "DELAYED", "Critical", ids[2]),
                    ("starting", "STARTING", "Normal", None), ("offline", "OFFLINE", "Normal", None),
                    ("black", "BLACK", "Normal", None), ("ended", "ENDED", "Normal", None)):
                if name in ("potential", "critical"):
                    served.store.update(incident, level=state and level)
                served.show(state, level, incident)
                shot(f"monitor_{name}")
            served.show("LIVE", "Normal")
            for name, where in (("incidents", "#incidents"), ("incident", f"#incident/{ids[2]}"),
                                ("performance", "#performance"), ("system", "#system")):
                page.goto(f"{served.url}/{where}")
                shot(name)
            page.goto(f"{review.url}/#monitor")
            shot("monitor_no_camera")
            page.goto(f"{review.url}/#review")
            shot("review_result" if a.review else "review_empty", 2)
            if size == "720p":
                page.click("#theme")
                page.goto(served.url)
                served.show("LIVE", "Critical", ids[2])
                shot("light_critical", 2)
                page.goto(f"{served.url}/#performance")
                shot("light_performance")
                served.show("LIVE", "Normal")
            served.stop()          # the page must say so, and never look normal
            page.goto("about:blank")
            served.start()
            page.goto(served.url)
            page.wait_for_timeout(1500)
            served.stop()
            shot("monitor_disconnected", 4)
            served.start()
            page.close()
        browser.close()
    served.stop()
    review.stop()
    print(f"screenshots in {out}; {len(errors)} console errors")
    for e in sorted(set(errors)):
        print(" ", e)


if __name__ == "__main__":
    main()

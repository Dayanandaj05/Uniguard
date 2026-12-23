"""Upload real files to a running review server (no camera) with the real models, and record what happens.

    python scripts/review_check.py --out docs/build/review_check.json FILE [FILE ...]
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8712"


def review(client: httpx.Client, path: Path) -> dict:
    began = time.monotonic()
    with path.open("rb") as fh:
        response = client.post("/api/recordings", files={"file": (path.name, fh)})
    if response.status_code != 200:
        return {"file": path.name, "state": "refused", "message": response.json()["detail"]}
    job = response.json()["id"]
    while (got := client.get(f"/api/recordings/{job}").json())["state"] == "running":
        time.sleep(1)
    row = {"file": path.name, "state": got["state"], "seconds": round(time.monotonic() - began, 1),
           "message": got["error"]}
    if got.get("result"):
        r, scene = got["result"], got["result"]["scene"]
        row |= {"duration_s": r["duration"], "flagged": [f"{m['level']} {m['module']}" for m in r["moments"]],
                "scene": None if scene is None else {"score": round(scene["score"], 3), "anomalous": scene["anomalous"]},
                "scene_error": r["scene_error"], "annotated_video": r["has_video"]}
    return row


def check_cancel(client: httpx.Client, path: Path) -> dict:
    with path.open("rb") as fh:
        job = client.post("/api/recordings", files={"file": (path.name, fh)}).json()["id"]
    time.sleep(8)
    state = client.post(f"/api/recordings/{job}/cancel").json()["state"]
    time.sleep(3)
    left = subprocess.run(["pgrep", "-f", job], capture_output=True, text=True).stdout.split()
    return {"file": path.name, "state": state, "processes_left": len(left)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    work = ROOT / "cache" / "build" / "review_check"
    server = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts" / "live.py"), "--port", "8712",
                               "--out", str(work)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        server.stdout.readline()  # "open http://..."
        client = httpx.Client(base_url=URL, timeout=120)
        for _ in range(100):
            try:
                client.get("/api/recordings")
                break
            except httpx.TransportError:
                time.sleep(0.2)
        result = {"data_source": "local files uploaded to the review server", "cancel": check_cancel(client, a.files[0])}
        print(json.dumps(result["cancel"]), flush=True)
        result["files"] = []
        for path in a.files:
            result["files"].append(review(client, path))
            print(json.dumps(result["files"][-1]), flush=True)
            Path(a.out).write_text(json.dumps(result, indent=1))
        with sync_playwright() as p:  # the screen of the last reviewed file with a scene result
            page = p.chromium.launch().new_page(viewport={"width": 1280, "height": 900})
            errors: list[str] = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.goto(f"{URL}/#review")
            expect(page.locator("#r-file")).to_be_enabled()
            page.locator("#r-file").set_input_files(str(a.files[-1]))
            page.locator("#r-go").click()
            expect(page.locator("progress")).to_be_visible()
            page.screenshot(path=str(work / "progress.png"), full_page=True)
            expect(page.get_by_text("Segments to review")).to_be_visible(timeout=600000)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(work / "result.png"), full_page=True)
            result["browser_console_errors"] = errors
        Path(a.out).write_text(json.dumps(result, indent=1))
        print("console errors:", errors)
    finally:
        server.send_signal(signal.SIGINT)  # the process started above
        server.wait(timeout=60)
    print("ALL DONE")


if __name__ == "__main__":
    main()

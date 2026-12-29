"""Play the demo's tests and videos in the running app and record what each raised, and when.

    python scripts/demo_check.py [--url http://127.0.0.1:8700] [--only violence_1 zone ...] [--out FILE.json] [--normal-s 20]

A clip with an expected alert is left as soon as that alert is there; a normal clip is watched for --normal-s seconds.
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
import urllib.request
from pathlib import Path

EXPECT = {"normal": None, "violence": "Violence", "fall": "fall", "help": "Calling for help", "down": "lying down", "zone": "Zone entry"}
TESTS = ["normal", "violence", "fall", "help", "zone"]


def call(url: str, data: bytes | None = None, kind: str = "application/json") -> dict:
    request = urllib.request.Request(url, data, {"Content-Type": kind} if data else {}, method="POST" if data else "GET")
    return json.loads(urllib.request.urlopen(request, timeout=60).read())


def send(url: str, path: Path) -> None:
    mark = uuid.uuid4().hex
    head = f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\nContent-Type: video/mp4\r\n\r\n'
    call(f"{url}/api/demo/videos", head.encode() + path.read_bytes() + f"\r\n--{mark}--\r\n".encode(), f"multipart/form-data; boundary={mark}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8700")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--normal-s", type=float, default=20.0)
    ap.add_argument("--limit-s", type=float, default=30.0, help="give up waiting for an alert after this long")
    ap.add_argument("--after-s", type=float, default=0.0, help="keep watching this long after the alert, for wrong extra ones")
    a = ap.parse_args()
    names = a.only or TESTS + sorted(p.stem for p in Path("demo_videos").glob("*.mp4"))
    rows, good = [], True
    for name in names:
        want = EXPECT[name.split("_")[0]]
        before = call(f"{a.url}/api/demo/state").get("decision")
        began, first = time.monotonic(), None
        if name in TESTS:
            call(f"{a.url}/api/demo", json.dumps({"scene": TESTS.index(name)}).encode())
        else:
            send(a.url, Path("demo_videos") / f"{name}.mp4")
        found, hit, slowest, at = [], None, 0.0, None
        while time.monotonic() - began < 15:   # the first answer about this video
            now = call(f"{a.url}/api/demo/state").get("decision")
            if now and now != before and now["end"] - now["start"] < 5.1 and time.monotonic() - began > 1.5:
                first = round(time.monotonic() - began, 1)
                break
            time.sleep(0.1)
        while (spent := time.monotonic() - began) < (a.normal_s if want is None else a.limit_s) and not (hit and spent >= at + a.after_s):
            s = call(f"{a.url}/api/demo/state")
            found = [(r["category"] if r["module"] == "Distress" else r["module"].capitalize(), r["level"], r["after_s"]) for r in s["detected"]]
            slowest = max(slowest, s["delay_s"] or 0.0) if s["state"] in ("LIVE", "DELAYED") else slowest
            hit = next((f for f in found if want and want.lower() in f[0].lower()), None)
            at = spent if hit and at is None else at
            time.sleep(0.15)
        extra = [f for f in found if f is not hit and not (want and want.lower() in f[0].lower())]
        ok = bool(hit) == bool(want) and not extra
        good &= ok
        rows.append({"clip": name, "expected": want, "first_answer_s": first, "seconds_to_alert": round(at, 1) if hit else None, "raised": found, "ok": ok,
                     "slowest_decision_s": slowest})
        print(f"{'ok  ' if ok else 'FAIL'} {name:<11} {('alert after %.1f s' % at) if hit else 'no alert':<20} {found} decision {slowest:.1f} s, first answer {first} s", flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"data_source": "demo/tests and demo_videos played live; clips chosen to work, not evidence of accuracy",
                                     "when": time.strftime("%Y-%m-%d %H:%M"), "clips": rows}, indent=1))
    raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()

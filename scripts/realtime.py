"""Gate: does the app keep up in real time? Cycles through the demo clips and samples the running app.

    python scripts/realtime.py --url http://127.0.0.1:8701 --minutes 15 --out outputs/cycles/gate/realtime.json
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def call(url: str, data: dict | None = None) -> dict:
    body = None if data is None else json.dumps(data).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"} if body else {})
    return json.loads(urllib.request.urlopen(request, timeout=30).read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8701")
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--clip-s", type=float, default=45.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    scenes = len(call(f"{a.url}/api/demo/state")["scenes"])
    began, clip, delays, states, failures = time.monotonic(), 0, [], {}, 0
    while time.monotonic() - began < 60 * a.minutes:
        call(f"{a.url}/api/demo", {"scene": clip % scenes})
        clip += 1
        start = time.monotonic()
        while time.monotonic() - start < a.clip_s:
            time.sleep(1.0)
            try:
                s = call(f"{a.url}/api/demo/state")
            except OSError:
                failures += 1
                continue
            states[s["state"]] = states.get(s["state"], 0) + 1
            if s["state"] in ("LIVE", "DELAYED") and s["delay_s"] is not None and time.monotonic() - start > 8:
                delays.append(s["delay_s"])
    system = call(f"{a.url}/api/system")
    delays.sort()
    result = {"data_source": "demo/tests played live, one after another", "minutes": a.minutes, "clips_played": clip,
              "samples": sum(states.values()), "states": states, "failed_requests": failures,
              "delay_typical_s": delays[len(delays) // 2], "delay_95_s": delays[int(0.95 * len(delays))], "delay_max_s": delays[-1],
              "dropped": system["dropped"], "counts": system["counts"],
              "workers_restarted": sum(w["restarts"] for w in system["workers"].values())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

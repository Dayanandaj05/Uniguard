"""Watch one round of the running staff demo and record what each scene raised, and when.

    python scripts/demo_rehearse.py --out outputs/demo_day/rehearsal_1.json [--url http://127.0.0.1:8700] [--note TEXT]

Reads the same status messages as the screen. The round starts with a reset, and ends when the first scene comes again.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import urllib.request
from pathlib import Path


def alarms(incidents: dict[int, dict]) -> list[str]:
    """What a scene raised, in order: category and highest level, without repeats."""
    out: list[str] = []
    for row in sorted(incidents.values(), key=lambda r: r["first_s"]):
        text = f"{row['module']}: {row['category']} ({row['level']})"
        if text not in out:
            out.append(text)
    return out


async def watch(url: str) -> list[dict]:
    """One entry per scene of one round."""
    import websockets

    def reset() -> None:
        request = urllib.request.Request(f"{url}/api/demo", json.dumps({"scene": 0, "reset": True}).encode(),
                                         {"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(request).read()

    scenes: list[dict] = []
    async with websockets.connect(url.replace("http", "ws") + "/ws") as socket:
        await asyncio.to_thread(reset)
        begun = time.monotonic()
        while True:
            message = json.loads(await socket.recv())
            now, status = time.monotonic(), message["status"]
            if now - begun < 1.0:
                continue
            index = status["scene_index"]
            if not scenes or scenes[-1]["index"] != index:
                if scenes:
                    scenes[-1]["seconds"] = round(now - scenes[-1]["at"], 1)
                    if index == 0:
                        return scenes
                known = {r["id"] for r in message["recent"]}
                scenes.append({"index": index, "scene": status["scenes"][index], "at": now if scenes else begun,
                               "incidents": {}, "states": [], "late_decision_s": 0.0})
            scene = scenes[-1]
            if status["state"] not in scene["states"]:
                scene["states"].append(status["state"])
            if status["state"] == "LIVE":
                scene["late_decision_s"] = max(scene["late_decision_s"], status["delay_s"] or 0.0)
            for row in message["recent"]:
                if row["id"] in known:
                    continue
                seen = scene["incidents"].setdefault(row["id"], {"first_s": round(now - scene["at"], 1), "levels": {}})
                seen.update({k: row[k] for k in ("module", "category", "level", "reason", "peak_score", "person")})
                seen["levels"].setdefault(row["level"], round(now - scene["at"], 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8700")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    expected = [c["expect"] for c in json.loads(Path("demo/demo_day.json").read_text())["clips"]]
    scenes = asyncio.run(watch(a.url))
    for s in scenes:
        s.pop("at")
        s.update(expected=expected[s["index"]], raised=alarms(s["incidents"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"data_source": "demo/demo_day.json played live by scripts/demo_day.sh", "note": a.note,
                                 "when": time.strftime("%Y-%m-%d %H:%M"), "scenes": scenes}, indent=1))
    for s in scenes:
        first = min((i["first_s"] for i in s["incidents"].values()), default=None)
        print(f"{s['index'] + 1} {s['scene']:<17} {s['seconds']:>5} s  expected {s['expected'] or 'nothing'}  "
              f"first at {first}  raised {s['raised'] or 'nothing'}  states {s['states']}  slowest {s['late_decision_s']} s")
    print("total", round(sum(s["seconds"] for s in scenes)), "s")


if __name__ == "__main__":
    main()

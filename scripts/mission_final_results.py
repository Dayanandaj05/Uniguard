"""Final figures, read from the locked-set result files: the Performance screen's rows and the old-against-new table.

    python scripts/mission_final_results.py  ->  configs/unseen_results_{mission,final}.json, docs/build/final_table.md

Two versions of the screen's rows: `mission` has the earlier fall model, `final` the video fall model, which is the
default since 27 Dec by Daya's choice after these results were known (EXPERIMENTS.md S10-F).

No number is typed here. A set that has not been scored yet is written as "pending" and left off the screen.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NEW, OLD = ROOT / "outputs/mission", ROOT / "outputs/experiments/2026-12-25_locked"


def wilson(k: int, n: int) -> list[float]:
    """95% interval of a share of k in n (events treated as independent, which flatters clips from one video)."""
    if not n:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
    return [max(0.0, mid - half), min(1.0, mid + half)]


def read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def pct(x: float, ci: list[float] | None = None) -> str:
    return f"{100 * x:.1f}%" + ("" if ci is None else f" [{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]")


def main() -> None:
    table = [("Function", "Set", "Clips", "Version", "Caught [95%]", "False alarms [95%]")]
    screen: list[dict] = []  # with the earlier fall model
    final: list[dict] = []  # with the video fall model

    def clips(name: str, where: str, version: str, r: dict) -> None:
        table.append((name, where, str(r["clips"]), version, pct(r["recall"], r["recall_ci95"]),
                      pct(r["false_alarm_rate"], r["false_alarm_rate_ci95"])))

    scfd = "Surveillance Camera Fight (CCTV)"
    old, new = read(OLD / "violence.json"), read(NEW / "regression_scfd.json")
    for level in ("potential", "critical"):
        clips(f"Violence, {level}", scfd, "before", old["models"]["VideoMAE (demo-new)"][level])
        r = new["models"]["VideoMAE (demo-mission)"][level]
        clips(f"Violence, {level}", scfd, "final", r)
        if level == "potential":
            screen.append({"category": "Violence", "set": "CCTV, about 2 seconds each, half of them fights, from another source, each judged alone; a live alert needs two windows in a row (set used twice, this model once)",
                           "clips": r["clips"], "recall": r["recall"], "accuracy": r["accuracy"], "false_alarm_rate": r["false_alarm_rate"],
                           "threshold_key": "violence_potential", "threshold": r["threshold"]})
    for name, label, said in (("oops", "OOPS-Fall (home accidents, hand-held)", "real accidents filmed by hand (OOPS-Fall; second use of this set, same model)"),
                              ("hare", "HARE (staged, 4 CCTV cameras)", "staged falls and normal movement on four CCTV cameras (HARE)")):
        d = read(NEW / f"locked_{name}.json")
        if d is None:
            table.append(("Falls", label, "pending", "final", "pending", "pending"))
            continue
        for model, version in (("optional (video model)", "**video model (default since 27 Dec)**"), ("live (keypoint forest)", "earlier model (switch)")):
            clips("Falls", label, version, d["models"][model])
        for rows, model, key, where in (
                (screen, "live (keypoint forest)", "fall", said),
                (final, "optional (video model)", "fall_video", said.replace("; second use of this set, same model", "; first use by this model")
                 + ". This fall model was made the default after this result was known")):
            r = d["models"][model]
            rows.append({"category": "Falls", "set": where, "clips": r["clips"], "recall": r["recall"],
                         "false_alarm_rate": r["false_alarm_rate"], "threshold_key": key, "threshold": r["threshold"]})
    zones = read(NEW / "locked_lisbon.json")
    for kind, name in (("entry", "Zone entry"), ("loitering", "Loitering")):
        r = zones["results"][kind]
        table.append((name, f"CAVIAR shopping centre ({zones['hours']:.2f} h)", f"{r['true']} events", "final (new)",
                      f"{pct(r['recall'], wilson(r['caught'], r['true']))}", f"{r['false_per_hour']:.0f} an hour"))
        screen.append({"category": name, "set": "a shopping centre corridor and shop front (CAVIAR)", "events": r["true"],
                       "hours": zones["hours"], "recall": r["recall"], "false_per_hour": r["false_per_hour"]})
    bags = read(NEW / "locked_bags.json")
    for kind, name in (("left", "Object left"), ("removed", "Object removed")):
        r = bags[kind]
        table.append((name, f"CAVIAR bags ({bags['minutes']:.1f} min)", f"{r['events']} events", "final (new)",
                      f"{r['caught']} of {r['events']}", f"{bags['other_alerts']} other alerts, both kinds"))
    shop = read(OLD / "shop.json")["models"]["per-person (live)"]
    clips("Suspicious", "MNNIT staged theft, unseen shop (25 Dec)", "before", shop)
    pose = read(NEW / "locked_poselift.json")
    table.append(("Theft by body pose", "PoseLift, real store (47 videos)", f"{pose['frames']} frames", "tried, not used",
                  f"{pct(pose['frames_caught_at_5pct_false'])} of theft frames", f"5% by design; AUC {pose['frame_auc']:.2f}"))

    lines = ["| " + " | ".join(row) + " |" for row in table]
    lines.insert(1, "|" + "---|" * len(table[0]))
    lines += ["", "False alarms on normal footage, whole live app (MEVA; the same footage for both, so its second use for the video model):"]
    for meva, rows, title in ((read(NEW / "meva_video_fall.json"), final, "Video fall model (default since 27 Dec)"),
                              (read(NEW / "locked_meva_live.json"), screen, "Earlier fall model (switch)")):
        lines += ["", f"**{title}**"]
        if meva is None:
            lines.append("pending")
            continue
        rate = lambda r: f"{r['alerts']} alerts, {r['per_hour']} an hour [{r['ci95'][0]}, {r['ci95'][1]}]"
        lines += ["", f"{meva['hours']} hours, {meva['videos']} files, 3 cameras.", "", "| Alert | Count and rate [95%] |", "|---|---|",
                  f"| All | {rate(meva['all_alerts'])} |", f"| Critical level | {rate(meva['critical'])} |"]
        lines += [f"| {k} | {rate(r)} |" for k, r in meva["by_category"].items()]
        rows.append({"category": "All alerts, default settings", "set": "normal footage from three cameras (MEVA)" + ("" if rows is screen else ", used once before with the earlier fall model; 23 of 132 videos were replayed live, so there may be a few more; without the later distress signs"),
                       "hours": meva["hours"], "false_per_hour": meva["all_alerts"]["per_hour"]})
    (ROOT / "docs/build/final_table.md").write_text("\n".join(lines) + "\n")
    final[:0] = [r for r in screen if r["category"] == "Violence"]
    at = len(final) - (final[-1]["category"] == "All alerts, default settings")
    final[at:at] = [r for r in screen if r["category"] in ("Zone entry", "Loitering")]
    for name, rows, files in (("mission", screen, "outputs/mission/{regression_scfd,locked_*}.json"),
                              ("final", final, "outputs/mission/{regression_scfd,locked_*,meva_video_fall}.json")):
        (ROOT / f"configs/unseen_results_{name}.json").write_text(json.dumps(
            {"data_source": f"{files}, by scripts/mission_final_results.py", "rows": rows}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

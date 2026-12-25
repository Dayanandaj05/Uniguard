"""Export reviewed alerts and compare a candidate threshold against them. Changes nothing in the live system.

    python scripts/export_reviews.py --incidents FOLDER_WITH_incidents.db --out cache/reviews
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.live.learning import write_report  # noqa: E402
from src.live.store import IncidentStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--incidents", required=True, type=Path, help="the folder that holds incidents.db")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    if not (a.incidents / "incidents.db").is_file():
        raise SystemExit("There is no incidents.db in that folder.")
    store = IncidentStore(a.incidents)
    print(json.dumps(write_report(store, a.out), indent=1))
    store.close()


if __name__ == "__main__":
    main()

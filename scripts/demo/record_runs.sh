#!/bin/bash
# Process every demo clip with the pinned config and keep the runs as "recorded run" backups (cache/demo_runs).
cd "$(dirname "$0")/../.." || exit 1
CONFIG="${UNIGUARD_DEMO:-configs/demo.yaml}"
RUNS=$(.venv/bin/python -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1])).get('recorded','cache/demo_runs'))" "$CONFIG")
for f in demo/clips/*; do
  n=$(basename "${f%.*}")
  HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_pipeline.py "$f" --config "$CONFIG" --out "$RUNS/$n" >/dev/null 2>&1 || echo "FAILED $n"
  .venv/bin/python - "$n" "$RUNS" <<'P'
import json, sys
n, runs = sys.argv[1:3]
d = json.load(open(f"{runs}/{n}/alerts.json")); log = json.load(open(f"{runs}/{n}/run_log.json"))
print(n, "total_s", log["total_s"], "stages", log["stages_s"], "alerts", [(a["module"], a["level"], a["timestamp"]) for a in d["alerts"]],
      "scores", [round(w["p_abnormal"], 4) for w in d["windows"]])
P
done

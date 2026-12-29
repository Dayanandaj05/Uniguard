#!/bin/bash
# Gate: every demo clip three times, each time from a cold start of the app. Results in outputs/cycles/gate/.
#   scripts/gate_clips.sh [PORT]
cd "$(dirname "$0")/.." || exit 1
PORT=${1:-8701}; OUT=outputs/cycles/gate; mkdir -p $OUT
for run in 1 2 3; do
  .venv/bin/python scripts/live.py --source demo:demo/demo_day.json --loop --port $PORT --out $OUT/app$run >$OUT/app$run.log 2>&1 &
  app=$!
  for _ in $(seq 180); do curl -s -o /dev/null --max-time 1 http://127.0.0.1:$PORT && break; sleep 0.5; done
  sleep 8
  echo "== cold start $run"
  .venv/bin/python scripts/demo_check.py --url http://127.0.0.1:$PORT --only normal violence fall help zone --normal-s 40 --after-s 4 --out $OUT/run$run.json
  kill $app; wait $app 2>/dev/null
done
grep -cE "Traceback|Error" $OUT/app?.log

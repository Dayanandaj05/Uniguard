#!/bin/sh
# Play the locked MEVA files through the live app until all listed ones are played; safe to stop and start again.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true
work=cache/mission/meva_live
want=$(grep -vc '^#' docs/build/locked_meva_normal.txt)
while [ "$(cat "$work"/part*/videos.jsonl 2>/dev/null | grep -c .)" -lt "$want" ]; do
  caffeinate -dims .venv/bin/python -u scripts/mission_meva_live.py run --videos cache/locked/meva_normal --work "$work"
  sleep 60
done
echo LOOP DONE

#!/bin/sh
# Overnight stability test. The Mac is kept awake while it runs; plug the charger in first.
#   scripts/soak.sh --hours 6
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true
exec caffeinate -dims .venv/bin/python -u scripts/soak.py "$@"

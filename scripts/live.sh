#!/bin/bash
# Watch a camera live. Works without a network.
#   scripts/live.sh --source webcam:0
#   scripts/live.sh --source rtsp://USER:PASSWORD@192.168.1.20:554/stream
#   scripts/live.sh --source file:demo/clips/1_violence_in_a_cafe.avi --loop
cd "$(dirname "$0")/.." || exit 1
[ -x .venv/bin/python ] || { echo "PROBLEM: no .venv (see README)"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true
exec .venv/bin/python scripts/live.py "$@"

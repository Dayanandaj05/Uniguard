#!/bin/bash
# Demo mode: ten licensed scenes and one simulated one, played as if they were a live camera. Needs no network.
#   scripts/demo_mode.sh [--loop]      then open http://127.0.0.1:8700
# The clips (demo/mode/, listed with their credits in demo/demo_mode.json) are not in git.
cd "$(dirname "$0")/.." || exit 1
exec scripts/live.sh --source demo:demo/demo_mode.json --out outputs/demo_mode "$@"

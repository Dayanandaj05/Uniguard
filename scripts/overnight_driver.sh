#!/bin/bash
# Start the unattended Kaggle queue in the background and keep the Mac awake while it runs.
cd "$(dirname "$0")/.." || exit 1
mkdir -p outputs/overnight cache/overnight
if [ -f cache/overnight/driver.pid ] && kill -0 "$(cat cache/overnight/driver.pid)" 2>/dev/null; then
  echo "driver already running (pid $(cat cache/overnight/driver.pid))"; exit 0
fi
nohup caffeinate -is .venv/bin/python -u scripts/overnight/driver.py >> outputs/overnight/driver.log 2>&1 &
echo $! > cache/overnight/driver.pid
echo "driver started (pid $!)"

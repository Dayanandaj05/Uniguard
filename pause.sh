#!/bin/bash
# Stop the build: mark it paused and suspend its background jobs. resume.sh continues them.
cd "$(dirname "$0")" || exit 1
touch "${UNIGUARD_PAUSE:-docs/build/PAUSE}"
scripts/jobs.sh suspend
echo "Paused. To go on: ./resume.sh"

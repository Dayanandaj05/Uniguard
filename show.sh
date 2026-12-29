#!/bin/bash
# Show the last version that passed its checks (./show). Pauses the build first. No internet needed.
#   ./show.sh             start and open the browser; Ctrl+C stops the app
#   ./show.sh --check     only check
cd "$(dirname "$0")" || exit 1
[ -x show/scripts/demo_day.sh ] || { echo "PROBLEM: ./show is missing. Run: git worktree add --detach show refs/tags/demo-day"; exit 1; }
./pause.sh
echo "Showing: $(git -C show describe --tags --always)"
exec show/scripts/demo_day.sh "$@"

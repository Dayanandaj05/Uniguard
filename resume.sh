#!/bin/bash
# Close the shown app, continue the build's jobs, remove the pause mark, print the goal to paste back.
cd "$(dirname "$0")" || exit 1
show=$(cd show 2>/dev/null && pwd -P)
for p in $(pgrep -f "scripts/live\.py"); do
  ps -o comm= -p "$p" | grep -qi python || continue
  where=$(lsof -a -p "$p" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')
  if [ -n "$show" ]; then case "$where/" in "$show"/*) kill "$p" && echo "Closed the shown app (process $p)";; esac; fi
done
scripts/jobs.sh continue
rm -f "${UNIGUARD_PAUSE:-docs/build/PAUSE}"
echo; echo "Paste this into Claude Code:"; echo
cat docs/build/GOAL.txt

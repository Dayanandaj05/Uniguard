#!/bin/bash
# Background jobs of the build. Only jobs listed here are ever suspended or continued.
#   scripts/jobs.sh start NAME command...   run detached, log to cache/cycles/NAME.log
#   scripts/jobs.sh suspend | continue | list
cd "$(dirname "$0")/.." || exit 1
DIR=cache/cycles; LIST="${UNIGUARD_JOBS:-$DIR/jobs.pids}"; mkdir -p "$DIR"; touch "$LIST"

tree() { echo "$1"; for c in $(pgrep -P "$1"); do tree "$c"; done; }
# a job is ours only if the process id still has the start time we recorded (ids are reused)
alive() { [ "$(ps -o lstart= -p "$1" 2>/dev/null)" = "$2" ]; }

case "$1" in
  start)
    name="$2"; shift 2
    nohup "$@" > "$DIR/$name.log" 2>&1 &
    pid=$!
    printf '%s\t%s\t%s\n' "$pid" "$(ps -o lstart= -p "$pid")" "$name" >> "$LIST"
    echo "$name: process $pid, log $DIR/$name.log" ;;
  suspend|continue|list)
    sig=STOP; [ "$1" = continue ] && sig=CONT
    keep=""
    while IFS=$'\t' read -r pid began name; do
      alive "$pid" "$began" || continue
      keep+="$pid"$'\t'"$began"$'\t'"$name"$'\n'
      if [ "$1" = list ]; then echo "$name: process $pid, state $(ps -o state= -p "$pid")"
      else kill -$sig $(tree "$pid") 2>/dev/null; echo "$name: $1 (process $pid)"; fi
    done < "$LIST"
    printf '%s' "$keep" > "$LIST" ;;
  *) echo "usage: scripts/jobs.sh start NAME command... | suspend | continue | list"; exit 1 ;;
esac

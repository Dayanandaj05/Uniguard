#!/bin/bash
# The staff demo in one command. Saved clips are played as if they were a live camera: no webcam, no internet, no messages sent.
#   scripts/demo_day.sh             check everything, start, open the browser. Ctrl+C stops it.
#   scripts/demo_day.sh --check     only check
#   scripts/demo_day.sh --no-open   do not open the browser
cd "$(dirname "$0")/.." || exit 1
PORT=8700; OPEN=1; ONLY=0
for a in "$@"; do case "$a" in
  --check) ONLY=1 ;; --no-open) OPEN=0 ;;
  *) echo "Unknown option: $a"; exit 1 ;;
esac; done
bad=0
ok()   { echo "  ok       $1"; }
warn() { echo "  NOTE     $1"; }
stop() { echo "  PROBLEM  $1"; bad=1; }

echo "UniGuard demo: checking"
if [ -x .venv/bin/python ]; then ok "Python environment"; else stop "The .venv folder is missing. Play the backup video in demo/backup/."; fi
missing=0
for f in weights/yolov8n-pose.pt weights/mission/violence/final.pt weights/person_crime.pt cache/demo_models/fall_classifier.joblib \
         weights/mission/fall_video/final_full weights/mission/fall_video/final_crop; do
  [ -s "$f" ] || [ -n "$(ls -A "$f" 2>/dev/null)" ] || { stop "Model file missing: $f (copy it from the weights backup)"; missing=1; }
done
[ $missing = 0 ] && ok "Model files (checksums are compared while loading)"
missing=0
for c in normal violence fall help zone; do
  [ -s "demo/tests/$c.mp4" ] || { stop "Clip missing: demo/tests/$c.mp4 (run: .venv/bin/python scripts/make_demo_videos.py)"; missing=1; }
done
[ $missing = 0 ] && ok "Five test clips"
n=$(ls demo_videos/*.mp4 2>/dev/null | wc -l | tr -d ' ')
if [ "$n" -gt 0 ]; then ok "Videos to upload: $n in demo_videos/"; else warn "demo_videos/ is empty (run: .venv/bin/python scripts/make_demo_videos.py)"; fi
free=$(df -g . | awk 'NR==2 {print $4}')
if [ "${free:-0}" -lt 2 ]; then stop "Only ${free} GB of disk space left. Free at least 2 GB."; else ok "Disk space: ${free} GB free"; fi
power=$(pmset -g batt 2>/dev/null); level=$(echo "$power" | grep -Eo '[0-9]+%' | head -1 | tr -d %)
if echo "$power" | grep -q "AC Power"; then ok "Charger connected, battery ${level:-?}%"
elif [ "${level:-100}" -lt 40 ]; then warn "Battery ${level}% and no charger. Plug in the charger."
else warn "On battery (${level:-?}%). Plug in the charger if you can."; fi
if pmset -g 2>/dev/null | grep -Eq "lowpowermode +1"; then warn "Low Power Mode is on: alerts will come later. Turn it off in System Settings, Battery."; fi

busy=$(ps -Ao pcpu=,comm= -r | awk '$1 > 25 && $0 !~ /WindowServer|kernel_task|python|Python|claude/ {n = split($0, p, "/"); print p[n]}' | head -3 | paste -sd, -)
[ -n "$busy" ] && warn "Busy program: $busy. Close games and video apps, they make the alerts late."

# old UniGuard programs: only ones started from this project
root=$(cd "$(git rev-parse --git-common-dir 2>/dev/null || echo .git)/.." && pwd -P)
old=""
for p in $(pgrep -f "scripts/live\.py|streamlit run src/app/dashboard\.py"); do
  ps -o comm= -p "$p" | grep -qi python || continue   # not a terminal or editor that only mentions the name
  where=$(lsof -a -p "$p" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')
  case "$where/" in "$root"/*) old="$old $p" ;; esac
done
if [ -n "$old" ] && [ $ONLY = 1 ]; then warn "UniGuard is already running. Starting the demo will close it."
elif [ -n "$old" ]; then
  kill $old 2>/dev/null
  for _ in $(seq 40); do kill -0 $old 2>/dev/null || break; sleep 0.5; done
  for p in $old; do kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null; done
  ok "Closed an older UniGuard"
fi
while [ $PORT -lt 8710 ] && lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; do
  [ $ONLY = 1 ] && [ -n "$old" ] && break
  PORT=$((PORT + 1))
done
if [ $PORT -ge 8710 ]; then stop "Ports 8700 to 8709 are all in use. Restart the Mac."
elif [ $PORT != 8700 ]; then warn "Another program uses port 8700. This demo uses $PORT."; else ok "Port 8700"; fi

[ $bad = 0 ] || { echo "Not started. If there is no time to fix it: open the video in demo/backup/."; exit 1; }
[ $ONLY = 1 ] && { echo "Everything is ready."; exit 0; }

URL="http://127.0.0.1:$PORT"; RUN="outputs/demo_day/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$RUN"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true
echo "Loading and warming up the models (about 20 seconds) ..."
.venv/bin/python scripts/live.py --source demo:demo/demo_day.json --loop --port "$PORT" --out "$RUN" >"$RUN/app.log" 2>&1 &
APP=$!
trap 'kill $APP 2>/dev/null; wait $APP 2>/dev/null; echo; echo "UniGuard stopped."; exit 0' INT TERM
caffeinate -dims -w $APP &
for _ in $(seq 240); do
  curl -s -o /dev/null --max-time 2 "$URL" && break
  kill -0 $APP 2>/dev/null || break
  sleep 0.5
done
if ! curl -s -o /dev/null --max-time 2 "$URL"; then
  kill $APP 2>/dev/null
  echo "PROBLEM: UniGuard did not start. Last lines of $RUN/app.log:"; tail -5 "$RUN/app.log"
  echo "Try the command once more. If it fails again, open the video in demo/backup/."; exit 1
fi
echo "READY: $URL"
echo "Keys: 1 to 5 switch test, U upload, R replay, F full screen. Ctrl+C here stops the demo."
[ $OPEN = 1 ] && open "$URL"
( sleep 25   # is this Mac fast enough right now?
  curl -s --max-time 5 "$URL/api/system" | .venv/bin/python -c '
import json, sys
s = json.load(sys.stdin)["speed"].get("Window end to decision", {}).get("typical_s")
if s is not None:
    print(f"Speed: a decision takes {s:.1f} s. " + ("Good." if s <= 2 else "TOO SLOW: close other programs, then start again."))' 2>/dev/null ) &
wait $APP
echo "UniGuard stopped by itself. Run the command again. Log: $RUN/app.log"; exit 1

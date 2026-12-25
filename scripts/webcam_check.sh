#!/bin/bash
# Two-minute self-guided check of the real webcam. Nothing is sent anywhere.
#   scripts/webcam_check.sh            (webcam 0)
#   SOURCE=webcam:1 scripts/webcam_check.sh
cd "$(dirname "$0")/.." || exit 1
[ -x .venv/bin/python ] || { echo "PROBLEM: no .venv (see README)"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true
SOURCE="${SOURCE:-webcam:0}"
OUT=outputs/webcam_check/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
cat <<'TEXT'
Stand the laptop so it sees you from head to knees, then do this while the clock runs:
   0 to 30 s   walk about and sit down once            (expected: nothing)
  30 to 50 s   cover your face with both hands          (expected: a distress alert)
  50 to 70 s   crouch                                   (crouching alerts are off: note what happens)
  70 to 90 s   lie down slowly on a mat or sofa         (expected: a lying-down alert)
  90 to 120 s  cover the lens with your hand            (expected: "Picture is black")
Do NOT act a fall or a fight.
TEXT
read -r -p "Press Return to start (Ctrl+C to leave)... "
.venv/bin/python scripts/live.py --source "$SOURCE" --no-ui --seconds 120 --out "$OUT" --summary "$OUT/summary.json" | tee "$OUT/log.txt"
echo
echo "Saved in $OUT (stays on this Mac). Write down what was missed or wrongly alerted."

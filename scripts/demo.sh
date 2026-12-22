#!/bin/bash
# Start the pinned UniGuard demo. Works without a network.
#   scripts/demo.sh            checks, warms the models up, opens the browser
#   scripts/demo.sh --check    checks and warm-up only
cd "$(dirname "$0")/.." || exit 1
PORT="${PORT:-8501}"
PY=.venv/bin/python
export UNIGUARD_DEMO="${UNIGUARD_DEMO:-configs/demo.yaml}"
fail() { echo "PROBLEM: $1"; exit 1; }
[ -x "$PY" ] || fail "no .venv. Run: python3.11 -m venv .venv && .venv/bin/pip install -r requirements-lock.txt"
$PY -c "import torch, cv2, ultralytics, deep_sort_realtime, streamlit, sklearn, joblib, yaml" 2>/dev/null \
  || fail "packages missing. Run: .venv/bin/pip install -r requirements-lock.txt"
$PY - <<'PY' || exit 1
import hashlib, os, sys, yaml
from pathlib import Path
d = yaml.safe_load(Path(os.environ["UNIGUARD_DEMO"]).read_text())
for k, p in d["weights"].items():
    if Path(p).is_dir():
        p = str(Path(p) / "final.pt")
    if not Path(p).is_file():
        sys.exit(f"PROBLEM: missing {k} weights: {p}")
    if hashlib.sha256(Path(p).read_bytes()).hexdigest() != d["sha256"][k]:
        sys.exit(f"PROBLEM: {p} is not the file the demo was checked with")
n = len(list(Path("demo/clips").glob("*.mp4")) + list(Path("demo/clips").glob("*.avi")))
if not n:
    sys.exit("PROBLEM: no clips in demo/clips (see demo/CLIPS.md)")
print(f"weights verified, {n} demo clips")
PY
[ -f "$HOME/.cache/torch/hub/checkpoints/mobilenet_v2-b0353104.pth" ] || ls "$HOME"/.cache/torch/hub/checkpoints/mobilenet_v2*.pth >/dev/null 2>&1 \
  || fail "MobileNetV2 ImageNet weights are not cached; connect to the internet once and run this again"
lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 && fail "port $PORT is in use. Close the other dashboard, or run: PORT=8502 scripts/demo.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true
CLIP=$(ls demo/clips/*.mp4 demo/clips/*.avi 2>/dev/null | head -1)
echo "warming up the models on $(basename "$CLIP") ..."
$PY scripts/run_pipeline.py "$CLIP" --config "$UNIGUARD_DEMO" --out cache/overnight/warmup > cache/overnight/warmup.log 2>&1 \
  || fail "warm-up failed; see cache/overnight/warmup.log"
echo "warm-up done"
[ "$1" = "--check" ] && exit 0
( for _ in $(seq 60); do curl -s "http://127.0.0.1:$PORT" >/dev/null && break; sleep 1; done; open "http://127.0.0.1:$PORT" ) &
echo "dashboard: http://127.0.0.1:$PORT  (Ctrl+C to stop)"
exec $PY -m streamlit run src/app/dashboard.py --server.port "$PORT"

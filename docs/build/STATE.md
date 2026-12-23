# Build state (branch live-v2)

## Finished
- Stage 0 (tag `build-stage-0`): baseline, five open VERIFY bugs fixed, docs updated.
- Stage 2 (tag `build-stage-2`): targets met, `docs/build/RESULTS.md`; no optimisation needed.
- Stage 1 (tag `build-stage-1`): live engine `src/live/`, `scripts/live.sh`, parity 12/12, `tests/test_live.py`.

## Current
- Stages 3 to 6 finished (tags `build-stage-3..6`).
- Stage 7: `scripts/soak.py` + `scripts/soak.sh` built; 9-minute smoke run fine. The Mac was on BATTERY (70% at
  02:55), so the 6 h plugged-in run is not possible yet. NOW: 1.5 h rehearsal (job below). Then: if `pmset -g batt`
  says AC, run `nohup scripts/soak.sh --hours 6 > cache/build/soak.log 2>&1 &`; otherwise leave it to Daya.
  Run nothing heavy while a soak runs.

## Resume
    cd ~/unigaurd && git checkout live-v2 && source .venv/bin/activate && pytest -q
    # offline: export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true

## Background jobs
- `nohup scripts/soak.sh --hours 1.5 ...`, PID 6338 6341, log cache/build/soak_rehearsal.log, started 24 Dec about 03:00.

## Open problems
- On the crowded cafe clip YOLOv8n-pose finds only 0 to 2 people in many frames, so the live view shows few boxes and
  attribution rests on few people. Same detector as file analysis; not changed.
- The banner turns red about 1 s after a person lands on clip 2: the tracker confirms their new ID only then.
- Violence has no onset time inside a window, so its banner still covers the whole window.

# Build state (branch live-v2)

## Finished
- Stage 0 (tag `build-stage-0`): baseline, five open VERIFY bugs fixed, docs updated.
- Stage 2 (tag `build-stage-2`): targets met, `docs/build/RESULTS.md`; no optimisation needed.
- Stage 1 (tag `build-stage-1`): live engine `src/live/`, `scripts/live.sh`, parity 12/12, `tests/test_live.py`.

## Current
- Stages 3 to 6 finished (tags `build-stage-3..6`). Stage 6: live fall model KEPT (`docs/build/RESULTS.md`). Own
  filmed clips (HUMAN_TODO 4) do not exist yet.
- NEXT: stage 7, soak test of at least 6 h (`scripts/soak.sh`).

## Resume
    cd ~/unigaurd && git checkout live-v2 && source .venv/bin/activate && pytest -q
    # offline: export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true

## Background jobs
None.

## Open problems
- On the crowded cafe clip YOLOv8n-pose finds only 0 to 2 people in many frames, so the live view shows few boxes and
  attribution rests on few people. Same detector as file analysis; not changed.
- The banner turns red about 1 s after a person lands on clip 2: the tracker confirms their new ID only then.
- Violence has no onset time inside a window, so its banner still covers the whole window.

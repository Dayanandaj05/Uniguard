# Build state (branch live-v2)

## Finished
- Stage 0 (tag `build-stage-0`): baseline, five open VERIFY bugs fixed, docs updated.
- Stage 2 (tag `build-stage-2`): targets met, `docs/build/RESULTS.md`; no optimisation needed.
- Stage 1 (tag `build-stage-1`): live engine `src/live/`, `scripts/live.sh`, parity 12/12, `tests/test_live.py`.

## Current
- Stages 3 and 4 finished (tags `build-stage-3`, `build-stage-4`). Real engine driven in a headless browser:
  `python scripts/ui_real_check.py demo/clips/1_violence_in_a_cafe.avi` (0 console errors).
- NEXT: stage 5. Code written, NOT run (`src/experts/scene_ucf.py`, `scripts/scene_review.py`,
  `scripts/scene_parity.py`, uncommitted with `scripts/overnight/ucf_extract.py`).
- Stage 6 (early work): filming instructions in HUMAN_TODO; false-alarm study done on cameras G419, G421, G420.
  Camera split: train G419 G421, tune G420, held-out G423 G330 (very short; all seen by earlier experiments).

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

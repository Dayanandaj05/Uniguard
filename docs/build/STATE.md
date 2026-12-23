# Build state (branch live-v2)

## Finished
- Stage 0 (tag `build-stage-0`): baseline, five open VERIFY bugs fixed, docs updated.
- Stage 2 (tag `build-stage-2`): targets met, `docs/build/RESULTS.md`; no optimisation needed.
- Stage 1 (tag `build-stage-1`): live engine `src/live/`, `scripts/live.sh`, parity 12/12, `tests/test_live.py`.

## Current
- Stage 3: committed (2245386). False alarms per hour being measured (job below). NEXT: record in RESULTS.md, lower a
  noisy category if needed, tag `build-stage-3`.
- Stage 4: committed (57da599); 8 API and 8 browser tests pass against a stand-in camera; 3 screenshot rounds done.
  NEXT (after the job, so it is not disturbed): run `scripts/live.sh --source file:...` with the real engine in a
  browser, then tag `build-stage-4`.
- Stage 5: code written, NOT run (`src/experts/scene_ucf.py`, `scripts/scene_review.py`, `scripts/scene_parity.py`,
  uncommitted with `scripts/overnight/ucf_extract.py`).
- Stage 6 (early work): filming instructions are in HUMAN_TODO; false-alarm study done on cameras G419, G421, G420
  (`scripts/study_fall_false_alarms.py`). Camera split: train G419 G421, tune G420, held-out G423 G330 (only 15 min
  each side of train and held-out; all cameras were looked at by earlier experiments).

## Resume
    cd ~/unigaurd && git checkout live-v2 && source .venv/bin/activate && pytest -q
    # offline: export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true

## Background jobs
- `nohup sh cache/build/meva.sh > cache/build/meva.log 2>&1 &`, PID 5035, started 24 Dec 01:04, about 80 min. Writes
  `docs/build/false_alarms_{demo_new,demo}.json`. Safe to restart: measured videos are skipped.

## Open problems
- The banner turns red about 1 s after a person lands on clip 2: the tracker confirms their new ID only then.
- Violence has no onset time inside a window, so its banner still covers the whole window.

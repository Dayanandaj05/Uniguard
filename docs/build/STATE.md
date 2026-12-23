# Build state (branch live-v2)

## Finished
- Stage 0 (tag `build-stage-0`): baseline, five open VERIFY bugs fixed, docs updated.
- Stage 2 (tag `build-stage-2`): targets met, `docs/build/RESULTS.md`; no optimisation needed.
- Stage 1 (tag `build-stage-1`): live engine `src/live/`, `scripts/live.sh`, parity 12/12, `tests/test_live.py`.

## Current
- Stages 0 to 6 finished (tags `build-stage-0..6`).
- Stage 7: 1.5 h rehearsal passed on battery (`docs/build/soak_rehearsal.json`). The 6 h run is Daya's (HUMAN_TODO 7);
  not tagged.
- NEXT: stage 8. Viva files drafted (EXPLAIN, QUESTIONS, DEMO); still to do: outputs/verify_final/VERIFY.md,
  NUMBERS.md, backup demo video, tag `final-candidate`, MORNING.md, DONE.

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

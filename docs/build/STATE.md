# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Done
- Sprint 0, 1 (tags sprint-0, sprint-1). LOCKED.md committed before training.
- Sprint 2 (tag sprint-2): rules in src/rules/, zone editor; CAVIAR tuning PARTIAL.
- Sprint 3 (tag sprint-3): violence retrained without label smoothing, live default configs/demo_mission.yaml.
- Sprint 5 part: Blender generator scripts/synth/, logic test on 80 clips. Sprint 6 attempt 1: pose anomaly AUC 0.61.
- Sprint 7 part: review export, webcam/Telegram scripts, status table on the Performance screen.

## Sprint 6 and 7 done (tags sprint-6, sprint-7). Sprint 8: all steps done but one (frozen: tag prereg-final)
Do not change models, thresholds or scoring code. Results are in docs/build/FINAL_RESULTS.md. No Kaggle job is left.
- Done: L1 to L7, live against file, 6-hour run (outputs/mission/soak_6h.json), every control (outputs/mission/controls.json).
- Running on 27 Dec 02:05: `scripts/mission_webcam_quality.py --out outputs/mission/webcam_quality.json` (log
  cache/mission/webcam.log, resumable). Then add its result to FINAL_RESULTS.md, pytest, tag sprint-8.
- Then Sprint 9: clean start test, tag mission-final, STATUS.md, print OUTCOME.md and pytest, push, create docs/build/DONE.

## Notes
- One torch-MPS job at a time (two together hung at 0% CPU). Kaggle: keep 3 h in reserve.
- PoseLift pickle files not opened; use its JSON.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Done
- Sprint 0, 1 (tags sprint-0, sprint-1). LOCKED.md committed before training.
- Sprint 2 (tag sprint-2): rules in src/rules/, zone editor; CAVIAR tuning PARTIAL.
- Sprint 3 (tag sprint-3): violence retrained without label smoothing, live default configs/demo_mission.yaml.
- Sprint 5 part: Blender generator scripts/synth/, logic test on 80 clips. Sprint 6 attempt 1: pose anomaly AUC 0.61.
- Sprint 7 part: review export, webcam/Telegram scripts, status table on the Performance screen.

## Running (26 Dec ~06:10)
- Kaggle GPU uniguard-m-theft-video (S6-V); log cache/mission/kg_theft.log
- Sprint 4 done (tag sprint-4).

## Next
1. When the theft job ends: record S6-V; experimental Watch mode or stop; FUNCTIONS; tag sprint-6.
2. Sprint 7 rest (demo mode after scoring), Sprint 8 (PREREG_FINAL, HARE, CAVIAR Lisbon, PoseLift, MEVA hours, 6 h run), Sprint 9.

## Notes
- One torch-MPS job at a time (two together hung at 0% CPU). Kaggle: keep 3 h in reserve.
- gdown 7.0.1 was installed for PoseLift and is not yet in requirements-lock.txt. PoseLift pickle files not opened; use its JSON.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

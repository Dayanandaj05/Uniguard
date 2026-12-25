# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Done
- Sprint 0, 1 (tags sprint-0, sprint-1). LOCKED.md committed before training.
- Sprint 2 (tag sprint-2): rules in src/rules/, zone editor; CAVIAR tuning PARTIAL.
- Sprint 3 (tag sprint-3): violence retrained without label smoothing, live default configs/demo_mission.yaml.
- Sprint 5 part: Blender generator scripts/synth/, logic test on 80 clips. Sprint 6 attempt 1: pose anomaly AUC 0.61.
- Sprint 7 part: review export, webcam/Telegram scripts, status table on the Performance screen.

## Running (25 Dec ~22:00)
- Kaggle CPU uniguard-m-fall-judge (final video fall models on CAUCAFall, GMDCSA 1,4); log cache/mission/kg_fall_judge.log

## Next
1. When the judge ends: unzip out.zip; scripts/mission_fall_verdict.py; record S4-V part 2; decide; cues; tag sprint-4; rerun scripts/mission_presets.py if the fall model changes.
2. Theft: third attempt (video model, needs GPU: resets 05:30 26 Dec); else experimental Watch mode (CLIP zero-shot, AUC 0.73), off by default. Tag sprint-6.
3. Sprint 7 (demo mode after scoring), Sprint 8 (PREREG_FINAL, HARE, CAVIAR Lisbon, PoseLift, MEVA hours, 6 h run), Sprint 9.

## Notes
- One torch-MPS job at a time (two together hung at 0% CPU). Kaggle: keep 3 h in reserve.
- gdown 7.0.1 was installed for PoseLift and is not yet in requirements-lock.txt. PoseLift pickle files not opened; use its JSON.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

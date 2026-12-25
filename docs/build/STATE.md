# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Done
- Sprint 0, 1 (tags sprint-0, sprint-1). LOCKED.md committed before training.
- Sprint 2 (tag sprint-2): rules in src/rules/, zone editor; CAVIAR tuning PARTIAL.
- Sprint 3 (tag sprint-3): violence retrained without label smoothing, live default configs/demo_mission.yaml.
- Sprint 5 part: Blender generator scripts/synth/, logic test on 80 clips. Sprint 6 attempt 1: pose anomaly AUC 0.61.
- Sprint 7 part: review export, webcam/Telegram scripts, status table on the Performance screen.

## Running (25 Dec ~18:10)
- Kaggle GPU uniguard-m-fall-train2 (fall video model, ~3.3 h); log cache/mission/kg_fall_train.log
- Local: Blender falls render (cache/mission/blender/falls, render_falls.log); faithfulness on CPU (cache/mission/faith.log)

## Next
1. When falls render ends: scripts/mission_blender_falls.py --sim cache/mission/blender/falls --out outputs/mission/blender_falls.json
2. When training ends: evaluate on CAUCAFall and GMDCSA 1,4; comparisons; over-time confirmation; tag sprint-4.
3. Sprint 6 remaining attempts (GPU after 05:30 reset), Sprint 7 presets/demo mode, Sprint 8 freeze and locked sets, 9.

## Notes
- One torch-MPS job at a time (two together hung at 0% CPU). Kaggle: keep 3 h in reserve.
- gdown 7.0.1 was installed for PoseLift and is not yet in requirements-lock.txt. PoseLift pickle files not opened; use its JSON.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

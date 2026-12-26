# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Done
- Sprint 0, 1 (tags sprint-0, sprint-1). LOCKED.md committed before training.
- Sprint 2 (tag sprint-2): rules in src/rules/, zone editor; CAVIAR tuning PARTIAL.
- Sprint 3 (tag sprint-3): violence retrained without label smoothing, live default configs/demo_mission.yaml.
- Sprint 5 part: Blender generator scripts/synth/, logic test on 80 clips. Sprint 6 attempt 1: pose anomaly AUC 0.61.
- Sprint 7 part: review export, webcam/Telegram scripts, status table on the Performance screen.

## Sprint 6 and 7 done (tags sprint-6, sprint-7). Sprint 8 running since 26 Dec (frozen: tag prereg-final)
Do not change models, thresholds or scoring code. Results go to docs/build/FINAL_RESULTS.md. State on 26 Dec 07:55:
- L3, L5, L6 scored. L4: `cache/mission/lisbon.log` -> outputs/mission/locked_lisbon.json (rerun the two commands in PREREG if cut).
- L1, L2: Kaggle `uniguard-m-hare`, `uniguard-m-oops` (pollers log cache/mission/kg_hare.log, kg_oops.log; output lands in
  cache/kaggle_runs/m-hare, m-oops; unzip out.zip to .../out; then scripts/mission_locked_falls.py, see its docstring).
- L7: needs all 132 files (`nohup sh scripts/mission_get_locked_meva.sh`), then
  `caffeinate -dims python scripts/mission_meva_live.py run --videos cache/locked/meva_normal --work cache/mission/meva_live`
  (about 11 h, resumable), then `report`. Nothing heavy beside it.
- Then live against offline, `scripts/soak.sh --hours 6`, control tests, Sprint 9.

## Notes
- One torch-MPS job at a time (two together hung at 0% CPU). Kaggle: keep 3 h in reserve.
- gdown 7.0.1 was installed for PoseLift and is not yet in requirements-lock.txt. PoseLift pickle files not opened; use its JSON.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

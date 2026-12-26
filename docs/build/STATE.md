# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Done
- Sprint 0, 1 (tags sprint-0, sprint-1). LOCKED.md committed before training.
- Sprint 2 (tag sprint-2): rules in src/rules/, zone editor; CAVIAR tuning PARTIAL.
- Sprint 3 (tag sprint-3): violence retrained without label smoothing, live default configs/demo_mission.yaml.
- Sprint 5 part: Blender generator scripts/synth/, logic test on 80 clips. Sprint 6 attempt 1: pose anomaly AUC 0.61.
- Sprint 7 part: review export, webcam/Telegram scripts, status table on the Performance screen.

## Sprint 6 and 7 done (tags sprint-6, sprint-7). Sprint 8 running since 26 Dec (frozen: tag prereg-final)
Do not change models, thresholds or scoring code. Results go to docs/build/FINAL_RESULTS.md. State on 26 Dec 08:14:
- L1 to L6 scored (L1: outputs/mission/locked_hare.json; L2: outputs/mission/locked_oops.json).
- No Kaggle job is left; m-hare2 and m-oops2 are done and fetched (logs cache/mission/kg_hare2.log, kg_oops2.log; output lands in
  cache/kaggle_runs/m-hare2, m-oops2; unzip out.zip to .../out; then scripts/mission_locked_falls.py, see its docstring).
  The runs without "2" failed at start; ignore them. m-hare2 is launched by a waiting shell when m-hare ends.
- L7: running, `nohup sh scripts/mission_meva_loop.sh > cache/mission/meva_live.log 2>&1 &` (resumable; ends with
  "LOOP DONE"), then `scripts/mission_meva_live.py report --work cache/mission/meva_live --out outputs/mission/locked_meva_live.json`.
  Downloads: `nohup sh scripts/mission_get_locked_meva.sh > cache/mission/get_meva_locked.log 2>&1 &` until 132 files.
- After L7, one at a time: `scripts/mission_locked_parity.py --out outputs/mission/locked_parity.json` (about 45 min),
  `scripts/soak.sh --hours 6`, control tests, pytest, Sprint 9.

## Notes
- One torch-MPS job at a time (two together hung at 0% CPU). Kaggle: keep 3 h in reserve.
- gdown 7.0.1 was installed for PoseLift and is not yet in requirements-lock.txt. PoseLift pickle files not opened; use its JSON.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Done
- Sprint 0, 1 (tags sprint-0, sprint-1). LOCKED.md committed before training.
- Sprint 2 (tag sprint-2): rules in src/rules/, zone editor; CAVIAR tuning PARTIAL.
- Sprint 3 (tag sprint-3): violence retrained without label smoothing, live default configs/demo_mission.yaml.
- Sprint 5 part: Blender generator scripts/synth/, logic test on 80 clips. Sprint 6 attempt 1: pose anomaly AUC 0.61.
- Sprint 7 part: review export, webcam/Telegram scripts, status table on the Performance screen.

## Sprint 6 and 7 done (tags sprint-6, sprint-7). Sprint 8 done (frozen: tag prereg-final)
Do not change models, thresholds or scoring code. Results are in docs/build/FINAL_RESULTS.md. No Kaggle job is left.
- Done: L1 to L7, live against file, 6-hour run (outputs/mission/soak_6h.json), every control (outputs/mission/controls.json).
- Done too: webcam-like quality (outputs/mission/webcam_quality.json, webcam_falls.json). Sprint 8 is complete (tag sprint-8).
- Sprint 9 is complete: clean start tested, tag mission-final, OUTCOME.md and docs/viva/ final. Nothing is left to run.

## Notes
- One torch-MPS job at a time (two together hung at 0% CPU). Kaggle: keep 3 h in reserve.
- PoseLift pickle files not opened; use its JSON.

## After the mission (27 Dec, Daya's instruction)
- Video fall model is the default; the earlier one is `--fall-model keypoints` (EXPERIMENTS.md S10-F, configs/demo_final.yaml).
- Hourly false alerts: `scripts/fall_switch_meva.py` screen, play, report (work in cache/mission/meva_video_fall; each step
  resumes). Then run `scripts/mission_final_results.py` and put the figure where the docs say "being measured".
- Next: DISTRESS_SPRINT.md. Branch from this version, not from mission-final, or the new default is lost.

## Distress sprint (docs/build/DISTRESS_SPRINT.md), started 27 Dec 17:48, branch `distress-sprint`
- Working copy: cache/mission/frozen_tree. The main folder stays on `mission`. cache/mission/frozen_meva belongs to the hourly
  fall measurement: leave it alone while that runs. Add files to git by name only (cache, outputs, weights are links).
- A done (DISTRESS_AUDIT.md). B: locked sets in DISTRESS_LOCKED.md; clips arrive in cache/distress_sprint/raw/{tune,locked}
  (`scripts/distress_keypoints.py fetch ...`, then `run ...` when the GPU is free; both resume).
- C: rules for help, down, protective in src/person/signs.py (tests/test_signs.py). Next: tune on the tuning clips, compare with
  a small temporal model for help, then wire into src/live/engine.py and the camera settings.
- Clock: 01:00 freeze and PREREG_DISTRESS.md, 02:30 checks, 04:15 stop, 05:00 done.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

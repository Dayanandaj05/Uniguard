# Build state (mission, docs/build/SPRINTS.md), branch `mission`

## Done
- Sprint 0, 1 (tags sprint-0, sprint-1). LOCKED.md committed before training.
- Sprint 2 (tag sprint-2): rules in src/rules/, zone editor; CAVIAR tuning PARTIAL.
- Sprint 3 (tag sprint-3): violence retrained without label smoothing, live default configs/demo_mission.yaml.
- Sprint 5 part: Blender generator scripts/synth/, logic test on 80 clips. Sprint 6 attempt 1: pose anomaly AUC 0.61.
- Sprint 7 part: review export, webcam/Telegram scripts, status table on the Performance screen.

## RESUMED 26 Dec ~07:15 (goal: finish Sprint 9). Sprint 4 done (tag sprint-4). pytest 271 passed.
Locked MEVA download restarted (log cache/mission/get_meva_locked.log). No locked set scored or looked at.

**Kaggle GPU job `dayanandaj/uniguard-m-theft-video` (S6-V): still running on Kaggle** (its local poller is stopped).
First direction seen in the log: MNNIT -> UCF shops AUC 0.63 (under the 0.75 bar); the other direction and the 5-fold
were not finished. Fetch when complete:

    cd ~/unigaurd && source .venv/bin/activate
    kaggle kernels status dayanandaj/uniguard-m-theft-video
    mkdir -p cache/kaggle_runs/m-theft-video
    kaggle kernels output dayanandaj/uniguard-m-theft-video -p cache/kaggle_runs/m-theft-video
    mkdir -p cache/kaggle_runs/m-theft-video/out && unzip -o cache/kaggle_runs/m-theft-video/out.zip -d cache/kaggle_runs/m-theft-video/out
    # result: out/theft_video.json

**Locked MEVA download (S8 normal footage): stopped at 18 of 132 files**, in cache/locked/meva_normal/
(720p; do not open them). Resume (skips finished files):

    nohup sh scripts/mission_get_locked_meva.sh > cache/mission/get_meva_locked.log 2>&1 &

## Next
1. Record S6-V; experimental theft Watch mode (CLIP zero-shot, off by default) or stop there; FUNCTIONS.md; tag sprint-6.
2. Sprint 7 rest (demo mode after scoring).
3. Sprint 8: commit docs/build/PREREG_FINAL.md first; then scripts/mission_hare.py (--kernels dayanandaj/uniguard-m-fall-train2),
   CAVIAR Lisbon, PoseLift, the locked MEVA hours through the live app, 6 h run.
4. Sprint 9: OUTCOME.md, viva docs, tests, docs/build/DONE.

## Notes
- One torch-MPS job at a time (two together hung at 0% CPU). Kaggle: keep 3 h in reserve.
- gdown 7.0.1 was installed for PoseLift and is not yet in requirements-lock.txt. PoseLift pickle files not opened; use its JSON.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

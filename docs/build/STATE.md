# Build state (night mission, docs/build/OVERNIGHT.md), branch `night`

## Phase A (24 Dec 22:25-23:00): confirmed
- 232 tests pass. Mac on mains. Kaggle GPU 19.2 h left (keep 3). No background jobs or running kernels at start.
- Build stages 0-8 done except HUMAN_TODO items; previous synthetic-fall run had been cut off and was restarted.

## Ranked plan (benefit to a real user per hour)
1. FALLS (weakest: 66% caught / 28% false alarms in live 5 s windows). Cause 1: trained on whole clips, judged on
   5 s windows. Cause 2: few rooms and cameras. Try: OmniFall segment labels -> window-level training; MCFD (new
   room, 8 cameras), synthetic OmniFall videos and more MEVA normals; a small temporal keypoint model.
2. SUSPICIOUS (about half caught): CLIP + VideoMAE scene model on 5 s windows, threshold from normal footage.
3. VIOLENCE: calibration and Critical threshold from out-of-fold scores; stress test.
4. Reliability (locked sets, false alarms per hour on new cameras, stress, calibration, live = offline, stability).

## Finished (25 Dec)
All phases of OVERNIGHT.md done; summary in MORNING.md, tag `night-best`. Open: F2 result (output not downloaded),
HUMAN_TODO items. Experiments are stopped.

## Resume
    cd ~/unigaurd && git checkout night && source .venv/bin/activate && pytest -q

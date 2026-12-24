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

## Jobs (24 Dec 22:45)
Local waiters `scripts/kaggle_job.py` (nohup; logs cache/night_*.log; output to cache/kaggle_runs/NAME/out.zip):
night-kp-oops, night-kp-mcfd (running); night-scenewin, night-kp-ofsyn, night-kp-meva-train (waiting for a GPU slot);
night-kp-meva-lock (not launched yet: after the training ones). Do NOT open OOPS or meva-lock outputs before the freeze.

## Done this night
- Regression on demo clips: 0 differences; tag night-base (pushed).
- F1 first run (local data): temporal model CAUCAFall 86% / 6% against live 66% / 28%. Second run waits for new data.
- S1: scene model on segments far better than per-person (89% vs 55% at 2.5% FA); S2 (real 5 s windows) waits.
- Violence: Critical recall is low because scores saturate (fights 0.89-0.96, threshold 0.946); no monotone fix.

## Exact next step
When a job finishes: unzip into cache/kaggle_runs/NAME/out; F1 second run
(`python scripts/night_falls.py --out outputs/experiments/2026-12-24_fall_windows/summary.json --extra DIRS`); S2 analysis.
Then: freeze, PREREG_NIGHT frozen section, app switch, stress test, calibration, locked scoring, soak, Finish.

## Resume
    cd ~/unigaurd && git checkout night && source .venv/bin/activate && pytest -q

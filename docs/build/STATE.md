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

## Jobs (25 Dec 00:57)
Outputs in cache/kaggle_runs/NAME/out.zip (unzip to .../out). Done: night-kp-mcfd, night-kp-ofsyn (unzipped).
Running: night-scenewin, night-kp-oops2 (first oops run died; resumable download added). Waiting: night-kp-meva-train.
Not launched: night-kp-meva-lock (after the training jobs). Do NOT open OOPS or meva-lock outputs before the freeze.

## Done this night
- Demo regression: 0 differences; tag night-base. F1 local run: passes (86%/6%); with MCFD: 84%/2% CAUCAFall but
  1 MEVA incident, fails. S1: scene segments 89% vs person 55%. S2 MEVA half: 2 incidents/0.67 h, 0.52 s per window.
- Stress tests (live models): violence robust; live fall model collapses under compression/noise/low fps.
- Incident page shows violence reliability sentence.

## Exact next step
1. night-scenewin done: `python scripts/night_scene_s2.py --features cache/kaggle_runs/night-scenewin/out --out outputs/experiments/2026-12-24_scene_live/s2.json`
2. night-kp-meva-train done: F1 second run `python scripts/night_falls.py --extra cache/kaggle_runs/{night-kp-mcfd,night-kp-ofsyn,night-kp-meva-train}/out --out outputs/experiments/2026-12-24_fall_windows/summary.json --save cache/night/fall_tcn.joblib`
3. Then: freeze, PREREG_NIGHT frozen section, app switch, fall stress test with new model, locked scoring, soak, Finish.

## Resume
    cd ~/unigaurd && git checkout night && source .venv/bin/activate && pytest -q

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

## State (25 Dec 05:02)
Done: F1 (keep live fall model: 1 held-out incident), F2 declared, S2 (scene not default, optional switch), locked
violence and shop sets scored once, stress tests, reliability sentence.
Running: Kaggle night-kp-meva-dev2 (F2 footage); local soak 1.5 h on the current default app with the locked cameras
(cache/night_soak.log, started 05:00, report outputs/experiments/2026-12-25_soak/soak.json).

## Exact next step
When dev2 is back: decide F2 (incidents of cache/night/fall_tcn.joblib on it; pass = 0). Then score OOPS and MEVA-lock
fall sets ONCE (scripts/night_locked.py falls / fall-alarms; data: unzip night-kp-oops2 and night-kp-meva-lock).
If F2 passes: configs/demo_night.yaml + results + live.yaml. Then finish: pytest, demo clips, browser check, live
replay, diff review, tag night-best, MORNING.md, DONE. If dev2 is not back by 05:45: keep the live fall model.

## Resume
    cd ~/unigaurd && git checkout night && source .venv/bin/activate && pytest -q

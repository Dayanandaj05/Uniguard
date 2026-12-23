# Morning summary, 24 Dec (about 05:00)

Branch `live-v2`, tag `final-candidate` (only bug fixes after it). Nothing was pushed. It is a single-camera live
prototype; longest continuous test 1.5 hours.

## Start it
    cd ~/unigaurd && git checkout live-v2 && source .venv/bin/activate
    scripts/live.sh --source file:demo/clips/2_fall_in_a_coffee_room.mp4 --loop
Then open http://127.0.0.1:8700. A real camera: `--source webcam:0` or `--source "rtsp://..."`. No `--source`: review
recordings only. Demo script: docs/viva/DEMO.md.
Fallback (earlier dashboard): `git checkout demo-today && UNIGUARD_DEMO=configs/demo_new.yaml scripts/demo.sh`.

## What works (run, not assumed)
- The five open faults of 23 Dec are fixed. 228 tests pass. The six demo clips give the same results as before.
- Live engine: file replay matches file analysis on 12/12; decision 0.7 s after each window (p95, 32 min, mains).
- One event, one incident; acknowledge / confirm / false alarm; evidence clip, pictures, heatmap; Telegram dry run.
- Screens: Monitor, Incidents, Review recording, Performance, System; desktop and phone width; browser tests.
- Review of a recording with the whole-video scene model.
- 1.5 h stability run with faults: no crash, 17/17 staged events caught, every fault recovered.
- Final report: outputs/verify_final/VERIFY.md. Viva notes, 25 questions, safe figures: docs/viva/.
- Backup video: demo/recording_live/*.webm.

## What failed or is weak
- **Falls are weaker than the figure you had.** As the system runs (5 s windows): 66% caught, 28% false alarms on
  CAUCAFall. The 60% / 6% judged whole clips. No replacement model passed the rule; the live model is unchanged.
- Suspicious activity catches about half; it only says "watch".
- Crowded scenes: few people detected (so attribution is poor) and frames dropped.
- False alarms were measured on only 0.67 h.
- The 6 h overnight test was NOT run (battery). No real webcam or IP camera was tried. Scene model parity on 2
  videos, not 5. Safari not tried.

## What you must do (exact steps in HUMAN_TODO.md)
1. Plug in the charger. Run the 6-hour test (item 7).
2. Try your webcam (item 2), and a phone camera if you can (item 3).
3. Film falls and normal movement (item 4).
4. Add 3 UCF training videos and run the parity script (item 5).
5. Use the windowed fall figures in the report and slides (item 6).

## Five things to check by hand
1. Webcam: "Starting", then "Nothing detected"; cover the lens: "Picture is black".
2. Fall clip: red band, Acknowledge, open details, the evidence clip plays at normal speed with sound off.
3. Pull the camera or stop the program: the screen must never stay green.
4. Performance screen: the figures match docs/viva/NUMBERS.md and you can explain the two fall numbers.
5. Read docs/viva/QUESTIONS.md aloud once, especially 2, 3, 5, 9 and 11.

## Things I changed that you should know
- Installed fastapi and httpx in .venv (allowed list); requirements.txt updated (requirements-lock.txt not).
- CLAUDE.md: two lines from stage 0 (separate alert states since 23 Dec; the demo builds and `live-v2`).
- scripts/overnight/ucf_extract.py: its feature function moved to module level so the review screen uses the same code.
- Left untouched and uncommitted: docs/build/{RUN.md,night.sh,view.py}, reports/, weights/.

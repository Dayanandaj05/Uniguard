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
- 28 Dec 03:10: hourly figure done and in the documents (0 falls in 10.81 h). The next lines are how it was made.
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
- Built (18:15): signs live (`src/live/engine.py`) and on recordings (`src/app/signs.py`), camera switches and times, rest areas,
  sudden running (`src/person/crowd.py`), locked scoring script `scripts/distress_final.py` (NOT run; needs PREREG_DISTRESS.md).
- Running: `distress_keypoints.py run tune`, then `run locked` by itself (extraction only). Then restart the hourly fall
  measurement from cache/mission/frozen_meva: `fall_switch_meva.py screen`, `play`, `report` (paused 18:00 at 11 videos).
- Findings so far: crouching looks like sitting (40 events an hour), so it only counts with a hand at the head. MCAD waves are
  mostly 2 s greetings: 42% keep a hand above the shoulder for 1.5 s. The small temporal model fires 12 times an hour on MEVA.
- C is decided except one check (19:00): D1 plain rule stays, D2 arm raising, D3 protective, D4 sudden running OFF by default.
- DONE 19:07: final settings (`help_whole.json`) and PREREG_DISTRESS.md committed. NEXT, in order (from 3): (1) when `run tune` ends: `distress_lifts_grid.py`, `distress_help_grid.py`, `distress_tune.py kth` on the full
  tuning set; settings change only by the rules in those files. (2) Commit the drafted `docs/build/PREREG_DISTRESS.md`.
  (3) `run locked` extracts by itself (752 MCAD, 271 KTH, 101 HuMoLs, 2 UMN). (4) then `distress_simulated.py`, restart the
  fall measurement, live speed check, demo clips. (5) `distress_final.py` once.
- Demo scenes added (19:18): `demo/mode/help.mp4`, `fall_still.mp4` in the main folder, playlist `demo/demo_mode.json`. Not yet played live
  (GPU busy): play them with scripts/demo_mode.sh and check that each raises one Distress incident with a clip and a plain reason.
- Full pytest passed at 19:08 and 19:17 (313).
- DEMO.md: the times of the two new rows (DD1, DD2) and all later rows must be filled from a live round of demo mode. QUESTIONS.md, NUMBERS.md, FUNCTIONS.md wait for final.json.
- 21:05: LOCKED SETS SCORED ONCE (`final.json`, `final_movement.json`), documents updated, code final. Running: 30-minute stability
  test (`outputs/distress/soak_30min.json`). THEN: full pytest, browser tests, `distress_regress.py`, outcome document, tag, push.
  The fall measurement is paused again (16 of 132 videos): restart `fall_switch_meva.py screen` after the stability test.
- 21:48: first stability run showed 5 to 8 s decisions in a crowd; fixed (D8, commit 8ee85d7). Second 30-minute run started 21:48, output
  `outputs/distress/soak_30min.json`. After it: full pytest, live round of demo mode, `distress_regress.py`, outcome, tag, push.
- 22:30: all final checks passed. Tag `distress-final`, push, DISTRESS_DONE. The hourly fall measurement is done as well (28 Dec 03:03). Nothing is left to run.
- Clock: 01:00 freeze and PREREG_DISTRESS.md, 02:30 checks, 04:15 stop, 05:00 done.

## Resume
    cd ~/unigaurd && git checkout mission && source .venv/bin/activate && pytest -q

## Staff demo (28-29 Dec), branch `demo-day`
- `scripts/demo_day.sh`, `demo/demo_day.json`, `docs/build/DEMO_DAY.md`. Nothing is left to run once the tag `demo-day` exists.

## Cycles (docs/build/CYCLES.md), started 29 Dec 19:03, branch `cycles`
- Setup 1-3 done: branch = tag demo-day + the 29 Dec demo rework (demo-live, fast-forward). `./show` = worktree on tag demo-day.
  `./show.sh`, `./pause.sh`, `./resume.sh`; background jobs only through `scripts/jobs.sh start NAME cmd` (so pause can suspend them).
- Note: `demo-day` is both a branch and a tag; write `refs/tags/demo-day`.
- NEXT: setup 4 (distress sign list), setup 5 (Stitch screens in docs/ui/stitch), then cycle 1.

## Cycle 1 (29 Dec, evening)
- Done: interface from the Stitch design; timing (first looks at 2 s and 3 s, end of clip judged); falls item was already done on 27 Dec.
- Gate so far: 3 cold starts identical (before the last clip-menu fix); screen sweep passed; 327+ tests passed before that fix.
- Offline chain started 19:53: `cache/cycles/offline.sh` (job `offline`, log `cache/cycles/offline.log`): tests, 3 cold starts,
  cycle 3 occlusion study (`outputs/cycles/occlusion/val_fights.jsonl`, resumable), 2 h real-time run (`outputs/cycles/long_run.json`).
- NEXT, in order: (1) read the chain log and `outputs/cycles/gate/realtime.json`; (2) if tests, clips and real time pass:
  `git tag show-1`, `git -C show checkout --detach refs/tags/show-1`, start `./show.sh` once, then `./resume.sh`
  (careful: show.sh creates docs/build/PAUSE, remove it after the trial); push; (3) cycle 2 (distress signs), then cycle 3 using
  the occlusion results.
- 30 Dec 02:40: gate passed; `./show` is on tag show-1 (started once, five clips right). Cycle 1 done.
- NEXT: cycle 2 (distress signs: hold time, plain reason, highlighted body points, look-alike tests; lock a set first), then
  cycle 3 with `outputs/cycles/occlusion/val_fights.jsonl` (145 fight clips already scored).
- 30 Dec ~04:30: show-2 (cycles 2 and 3 first part: lit body points, look-alike tests, hiding test or "Could not tell who",
  append-only history, checksums, reviewer, export). Gate: 350 tests, 15/15 clips, 15 min live with nothing late.
- NEXT: cycle 4 (fewer misses: small or overlapping people, night, compression, getting up read as a fall, short fights),
  measured on tuning or validation footage only, rule committed before each result. Left from cycle 2: a two-weak-signs
  check on real video. Left from cycle 3: nothing required.
- 30 Dec 04:35: commit 4dcf4ae (who answered about 8 s after the alert) is NOT promoted: its 15-minute run had 31 late
  samples of 899 while PixelWorld held the Mac at load 16. Job `gate_idle` repeats the gate once the Mac is free
  (log cache/cycles/gate_idle.log); promote as show-3 only if nothing is late. Trial-start a new show copy with
  `show/scripts/demo_day.sh --no-open` (it creates no PAUSE file); leave docs/build/PAUSE to Daya.
- Cycle 4 step 1 running: scripts/hard_conditions.py (rule inside), results outputs/cycles/hard_conditions/summary.json.
- 30 Dec ~05:30: cycle 4 check: no violence recall lost on dark/compressed/low-res validation clips. 13 awkward uploads all
  end in an answer or a plain refusal (scripts/odd_videos.py; a 2 fps video used to hang, fixed). Still waiting: `gate_idle`
  for show-3 (restart it if it is not listed by scripts/jobs.sh list).
- 30 Dec ~06:05: show-3 promoted (started once from ./show, five clips right). Gate: 351 tests, 15/15, 15 min nothing late.
- NEXT: cycle 5+: rank by benefit to the guard (CYCLES.md). Candidates: "Checking who" lasts about 8 s (could it be shorter?);
  two weak distress signs on real video; getting up read as a fall on tuning clips; simpler code.
- 30 Dec ~07:35: 2 h fault run on the current code (outputs/cycles/soak_2h.json): 23 of 23 staged events caught, faults
  recovered, one (injected) worker restart, memory +49 MB/h, one distress Potential false alert in 0.63 h of normal footage.
  Gate running for show-4 (sign time limit on the alert).
- 30 Dec ~08:05: show-4 promoted (server code same as show-3; only wording changed). One of four trial starts gave no
  calling-for-help alert within 14 s (incident stayed at Watch; a macOS "Storage" process was busy). Three repeats alerted.
- NEXT: find out how close that clip is to missing: the help sign reaches Potential only when the wave has lasted 4 s, and
  dropped tracking frames delay it. Do not change the sign's thresholds for one demo clip; a longer or repeated clip is fine.
- 30 Dec ~08:40: wave start fix tried: 260 -> 294 of 320 starts alert, but 3 vs 2 alerts on staged falls, so NOT adopted by
  its rule (Daya's decision, HUMAN_TODO). Help holds at low tracking rates (26 of 32 at 4 fps, scripts/help_frame_rate.py).
- NEXT: cycle 5+: simpler code (unused parts left by the new interface), wording, speed. No further tuning without a new rule.
- 30 Dec ~09:15: show-5 promoted (plain evidence banner). Committed after it: "(best guess)" wording, not yet gated.
- NEXT: cycle 5+: read every guard-facing word once more (incident Details, Telegram text, notices); then speed of "Checking who".
- 30 Dec ~10:50: show-6 passed the gate (784 live, nothing late) but its trial start ran late with Roblox and Firefox open, so
  ./show is back on show-5. NEXT: when Roblox is closed, `git -C show checkout --detach refs/tags/show-6`, start
  show/scripts/demo_day.sh --no-open, check the five clips with scripts/ui_shots.py, and record it in SHOW.md.
- 30 Dec ~11:05: Daya is demoing show-5 (`./show.sh`). Start nothing while docs/build/PAUSE exists or a demo is on.
  EXACT NEXT STEP, after `./resume.sh` with Roblox closed: trial-start show-6 (checkout in ./show, demo_day.sh --no-open,
  scripts/ui_shots.py, record in SHOW.md); if it is not clean, go back to show-5.
- 30 Dec ~11:50: resumed after the demo. show-6 trial 2: no calling-for-help alert on the first pass (load 7-8, Swift compiles,
  battery), three repeats alerted. ./show left on show-5. NEXT: retry the show-6 trial when load is low and on the charger.
- 30 Dec 12:02: show-6 promoted (clean trial: five clips right). The calling-for-help clip can alert late or not at all on a
  loaded Mac; close other programs before a demo, or press 4 again.
- NEXT: cycle 7: how long the help alert takes when the Mac is busy, measured, before any change.
- Cycle 7 result: typical time from start of waving to the alert is 5.6 s at full rate and 5.8 s at 4 frames a second
  (outputs/cycles/help_frame_rate.json, KTH tuning), so skipped tracking frames do not explain late alerts on a busy Mac;
  late decisions do. No change made.
- NEXT: nothing with a measurable gain is queued. Open for Daya: the wave start fix (HUMAN_TODO); own-camera test.
- EXACT NEXT STEP (cycle 8): screenshot the camera-mode screens (Review recording, Camera setup, System) from
  `live.py --source file:demo/tests/help.mp4 --loop --port 8701`, light and dark; fix what is wrong or unreadable.
- 30 Dec 12:31: show-7 gate failed on a loaded Mac (load 11-16, macOS maintenance): 103 late samples of 900. ./show stays
  on show-6. EXACT NEXT STEP: `gate_idle` (now waits for load below 4) reruns; promote show-7 only if nothing is late.
- 30 Dec 12:56: second show-7 gate: 10 late of 900 with load 4-5; not promoted. One more run queued for load below 3; if that
  one is late too, look for a cause in the code since show-6 (only camera-mode pages changed, so expect none).
- 30 Dec 13:20: third show-7 gate: 3 late of 900. Since show-6 the app's code changed only in camera-mode pages (pages.js,
  setup.js), which the demo never loads, so the lateness is the Mac, not the change. NOT promoted; no more retries.
  EXACT NEXT STEP: with the next change that touches the running app, gate and promote both together.
- EXACT NEXT STEP (cycle 9): run "Review recording" end to end in the browser (live.py with no source, upload
  demo/tests/violence.mp4 and fall.mp4), fix what is broken, then gate and promote it together with the System page fix.
- Cycle 9 result: Review recording works end to end on violence.mp4 and fall.mp4; flagged moments now in plain words.
  EXACT NEXT STEP: `gate_idle` runs (waits for load below 3); if nothing is late, tag show-7 at HEAD, move ./show, trial start.
- 30 Dec 13:56: show-7 promoted (gate: 15/15, 788 live, 0 late; clean trial start). All three camera-mode screens checked.
  NEXT: nothing queued beyond Daya's items (HUMAN_TODO: wave start fix, own camera).
- EXACT NEXT STEP (cycle 10): exercise Camera setup in the browser (draw a zone, save, delete; object rules; sensitivity;
  sign switches) on a temporary rules file, never the real one; fix what is broken; gate and promote if the app changes.
- Cycle 10 result: Camera setup works (zone save/remove, sensitivity, sign switches, object rules; temporary rules file). No
  change to the app.
- EXACT NEXT STEP (cycle 11): the 6-hour fault run on the current code, `scripts/jobs.sh start soak6 scripts/soak.sh --hours 6`,
  only on the charger (./show.sh suspends it for a demo); then save its report to outputs/cycles/soak_6h.json.
- 30 Dec 14:20: six-hour run stopped after 20 min (Daya was using Roblox); restarts when the Mac is free and on the charger.
- 30 Dec ~16:05: PAUSED at Daya's word (packing up). Six-hour run stopped at about 45 min (live, no tracebacks; not a result).
  ./show = show-7, clean tree apart from untracked files that were there before. EXACT NEXT STEP after resume (cycle 11):
  on the charger with the Mac free, `scripts/jobs.sh start soak6 scripts/soak.sh --hours 6`, report to
  outputs/cycles/soak_6h.json.
- Cycle 11 result (30 Dec 23:36, stopped early for Roblox, clean stop): 3.9 of 6 h. 23/23 violence and 23/23 distress
  staged events caught, 8/8 faults recovered, 2 injected worker restarts, decision delay steady at about 1.0 s. Memory about
  1.5 GB at start, 2.2-2.6 GB from minute 40 on with no further climb. False alerts: 1 Distress Potential in 0.63 h of
  unique normal footage. Report: outputs/cycles/soak_4h.json. Not repeated: the 6 h run passed on 27 Dec.
  EXACT NEXT STEP (cycle 12, on a free Mac): look at the clip and frame behind that one Distress alert (read only; MEVA is
  used footage, so no tuning on it) and check whether the reason shown to a person is clear; fix wording only.
- Cycle 12 result: the alert's pictures had been removed by the run's storage-full test and the moment did not alert again,
  so it cannot be judged. Wording already plain on screen; the raw text is shown only as "Model reason". No change.
  EXACT NEXT STEP (cycle 13, on a free Mac, no Roblox): the help clip has sometimes given no alert within 14 s of a trial
  start; cold-start show-7 five times, time the first alert of each of the five clips, and record the spread.
- Cycle 13 result (31 Dec, show-7): five cold starts with the Mac free, every clip alerted every time (help 6.1-6.5 s,
  violence/fall/zone 8.7-9.1 s; normal quiet). Five more with 8 busy processes (load about 12): again all alerted (help
  7.2-9.6 s, others 9.2-11.1 s). The one-off missing help alert at 14 s was not reproduced. No change.
  outputs/cycles/start_timing_idle.json and start_timing_loaded.json.
  EXACT NEXT STEP (cycle 14): the same five-clip timing from the second play of each clip (switch scenes back and forth ten
  times without restarting), to check no alert is lost or carried over between scenes during a live demo.
- Cycle 14 result: one start, 50 scene switches in mixed order (seed 42): 50 of 50 right (own alert, or none for normal),
  nothing carried over 1.2 s after a switch. outputs/cycles/switching.json. No change.
  EXACT NEXT STEP (cycle 15): upload videos from demo_videos/ during a running show-7 demo, then switch back to the five
  scenes; check the upload is answered and the scenes still behave.
- Cycle 15 result: all 14 demo videos uploaded into one running show-7 demo, then the five scenes: 19 of 19 behaved, no page
  errors. violence_3 alerts at the lower level ("Possible violence"), which is a violence alert, not a miss. Videos were
  chosen because they work, so this says nothing about accuracy. outputs/cycles/uploads.json.
  EXACT NEXT STEP (cycle 16): nothing in the app is known to be broken. Waiting on Daya: wave start fix (HUMAN_TODO) and a
  test with Daya's own camera. Next automatic cycle: re-run the full 6 h fault test on a free Mac on the charger.
- Cycle 16 result (31 Dec 07:51): full 6.0 h run on show-7 code passed. 36/36 distress and 35/35 violence staged events, 12/12
  faults recovered, 3 injected restarts, 0.92 s decision delay first and last fifth, memory flat about 3.1 GB, ended cleanly.
  False alerts on 0.63 h unique normal footage: 1 Distress Potential and 1 Watch. outputs/cycles/soak_6h.json.
  EXACT NEXT STEP (cycle 17): waiting on Daya (wave start fix in HUMAN_TODO, own-camera test). Without that: compare the
  numbers in docs/viva/NUMBERS.md and FUNCTIONS.md with what show-7 does now and fix any stale line (docs only).
- Cycle 17 result: NUMBERS.md and FUNCTIONS.md compared with show-7; one line added for the latest stability run, nothing else
  stale found by that comparison (a skim, not a re-measurement). EXACT NEXT STEP (cycle 18): waiting on Daya's two items.
- Cycle 18 (31 Dec): Daya chose to switch on the wave start fix (rule had failed: 3 vs 2 of 161 staged-fall clips). Tuning
  figures reproduce the tested ones; kept-aside sets re-used once: KTH waving 66 -> 67 of 68, no change in false alarms
  (outputs/distress/final_lifts_fix.json). 357 tests. EXACT NEXT STEP: gate (`gate_idle`, free Mac), then show-8.
- 31 Dec 10:22: show-8 promoted (gate: 15/15, 788 live, 0 late; clean trial start, five clips right). EXACT NEXT STEP
  (cycle 19): waiting on Daya's own-camera test; fix what it shows.
- 31 Dec: PAUSED at Daya's word, "continue soon". Nothing of mine running; ./show = show-8. EXACT NEXT STEP after resume
  (cycle 19): Daya's own-camera test with `scripts/live.sh --source webcam:0`; fix what it shows.
- 1 Jan: STOPPED at Daya's word. Nothing running; ./show = show-8. EXACT NEXT STEP when resumed: Daya's own-camera test
  (`scripts/live.sh --source webcam:0`) and fix what it shows; or start the report and slides.

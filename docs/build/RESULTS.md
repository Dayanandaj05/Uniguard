# Measured results of the live build

## Stage 0: regression after the five bug fixes
- Command: `python scripts/regression.py run --out cache/build/after_stage0` then
  `python scripts/regression.py compare docs/build/baseline cache/build/after_stage0`.
- Six demo clips, configs `demo_new.yaml` and `demo.yaml`: 0 differences (scores within 0.005, same levels and alerts).
- Tests: 186 passed (`pytest -q`); new ones in `tests/test_stage0_bugs.py`.
- Visual check: clip 2 annotated and evidence video, banner neutral until the alerted track is down (event 6.48 s, alert 7.24 s).

## Stage 1: live engine
- Command: `python scripts/live_parity.py` -> `docs/build/live_parity.json` (each demo clip replayed at real speed).
- 12 of 12 runs (6 clips x demo_new and demo configs) give the same alert category and level as file analysis.
  Largest score difference 0.012 (fall, clip 2, one frame not tracked); violence scores identical.
- Failure tests (`tests/test_live.py`, fake camera and models): dead camera, frozen, black, changing frame rate, empty
  scene, crashed scorer, slow scorer, stop with evidence pending. `pytest -q`: 199 passed.
- Still-picture check: longest unchanged stretch in 40 min of MEVA footage 1.5 s (FROZEN needs 5 s).
- RTSP: only a refused address was tried (OFFLINE, password masked, clean stop). No real camera or webcam yet.

## Stage 2: real-time speed (MacBook Air M4, mains power, config demo_new)
- Commands: `python scripts/live_bench.py cache/build/bench/mix720.mp4 --minutes 10 --out docs/build/bench_stage2_before.json`
  and `--minutes 32 --out docs/build/bench_stage2_30min.json`. Source: the six demo clips and 60 s of MEVA footage,
  all scaled to 720p 30 fps, looped.

| Measure | 10 min | 32 min | Target |
|---|---|---|---|
| Window end to decision, p50 / p95 / max | 0.46 / 0.69 / 0.76 s | 0.45 / 0.68 / 0.76 s | p95 under 2.0 s, alert within 3 s |
| p95 in the first / last fifth of the run | 0.68 / 0.67 s | 0.70 / 0.67 s | not growing |
| Frames tracked | 17,881 of 18,027 | 57,232 of 57,624 (0.7% dropped) | |
| Windows dropped | 0 | 0 | |
| Tracking per frame, p50 / p95 | 23 / 40 ms | 23 / 40 ms | |
| Violence (VideoMAE, CPU) per window, p95 | 0.44 s | 0.43 s | |
| Memory, first / last / max | 2.7 / 2.8 / 3.6 GB | 2.6 / 2.7 / 3.6 GB | flat |

- Both targets met without any optimisation, so none of the six listed changes was applied (no before/after to show).
- "Alert within 3 s" is from the window's end. Violence also needs two windows in a row, so after a fight starts the
  alert takes up to about 5 s plus this delay.
- Scope: one 720p camera and at most a few people. Crowded scenes cost more per frame and were not stress-tested.

## Stage 6 step 2: what the strong fall model's false alarms have in common (24 Dec)
`python scripts/study_fall_false_alarms.py --videos G419 G421 G420 --out outputs/experiments/2026-12-24_fall_fp_study/summary.json`
On normal MEVA footage from three cameras it flags 76 of 103 tracked people. The suspected causes do not explain it:
flagged and unflagged people have the same visible joints (median 14.6 vs 14.5 of 17), similar size (282 vs 263 px
tall, only 4 of 103 are under 160 px) and similar tracker jumps; flagged people have their legs MORE often visible.
So a quality gate ("unknown" for unclear people) cannot fix it: the model and its 85% recall threshold do not fit
this footage. Real normal footage as training negatives (step 4) is the thing to try.

## Stage 3: false alarms per hour of the live engine on normal footage (24 Dec)
`python scripts/live_false_alarms.py --videos cache/normal/meva --work cache/build/meva_demo_new --models configs/demo_new.yaml --out docs/build/false_alarms_demo_new.json`
(and the same with `demo`). MEVA, 8 videos, **0.67 hours**, replayed in real time. Not used to set any threshold, but
used as an adoption gate in earlier experiments, and not hand-checked (every incident counts as false).

| Category (level) | demo-new | demo | Per hour |
|---|---|---|---|
| Violence (Potential or Critical) | 0 | 0 | 0 |
| Falls (Critical) | 0 | 0 | 0 |
| Posture: hands over face 1, lying down 1 (Potential) | 2 | 2 | 3.0 |
| Suspicious activity (Watch, never an alarm) | 2 | 2 | 3.0 |

The footage is short: a count of 0 is still compatible with about 4.5 false alarms an hour, and 2 with anything from
about 0.4 to 11 an hour (95%, Poisson). No level was changed: the only noisy category, suspicious activity, is already
at Watch. One crowded video (G421) made tracking drop about 2,000 of 9,000 frames (22%) in both runs; no scoring
window was skipped, but speed depends on how many people are in view.

## Stage 5: review of a recording (24 Dec)
Parity of the scene model on this Mac against the features it was trained on
(`python scripts/scene_parity.py cache/demo_candidates/{Shoplifting006,Burglary014}_x264.mp4 --out docs/build/scene_parity.json`,
2 UCF-Crime training videos; the brief asks for 5, see HUMAN_TODO): feature cosine similarity at least 0.999 (VideoMAE)
and 0.993 (CLIP), video score within 0.022 logits, segment scores within 0.75 logits, same decision on both.

Real uploads (`python scripts/review_check.py`, `docs/build/review_check.json`):

| File | Outcome | Time |
|---|---|---|
| normal, 11 s | nothing flagged, scene 0.007 | 27 s |
| 1 s and 1 frame | nothing flagged (scene model answered 0.0; it now refuses under 5 s) | 18 s |
| random bytes, truncated MP4 | plain "cannot read this video" | 3 s |
| normal surveillance, 5 min | nothing flagged, scene 0.337 (not marked) | 3.9 min |
| shoplifting, 105 s (a TRAINING video of the scene model, so no evidence of accuracy) | Watch suspicious, Potential violence, scene 1.0 | 1.8 min |
| cancel after 8 s | cancelled, no process left | |

The annotated video is written by the file pipeline and calls suspicious activity "Potential"; the screens call it
"Watch".

## Stage 6: fall detection with real footage in training (24 Dec). Decision: KEEP the live model
`python scripts/fall_live_candidates.py --out outputs/experiments/2026-12-24_fall_live_candidates/summary.json`
(copy: `docs/build/fall_stage6.json`). Rule committed before results (90677d4). 12 candidates (two feature sets,
three classifiers, with and without confirmation over time), quality gate on, 441 normal MEVA windows (cameras G419,
G421) as extra negatives, tuned on G420. Judged in 5-second windows, as live mode does.

| | Live model (0.650) | Best new candidate (rich features, extra trees, 0.841) |
|---|---|---|
| CAUCAFall falls caught (50) | 66% | 32% |
| CAUCAFall false alarms (50 normal clips) | 28% | 4% |
| Incidents on held-out cameras G423, G330 (0.25 h) | 0 | 0 |

The new candidate raises far fewer false alarms but misses two falls in three, so it fails the first condition. The
held-out footage is too short to separate the two (0 in 0.25 h is compatible with about 12 an hour). Confirmation
over time lowered recall in every pair at these thresholds. Out-of-fold recall on the other fall clips was at most
35% for every candidate at the 10% false-alarm budget.

**Correction found here:** the CAUCAFall figures quoted for the live fall model (60% caught, 6% false alarms) judge
each 10-second clip as a whole. Judged in 5-second windows, as the pipeline and live mode actually do, the same model
and threshold give **66% and 28%**. The Performance screen now shows both.

## Stage 7: stability, 1.5 h rehearsal ON BATTERY (24 Dec). The 6 h plugged-in run is NOT RUN
`scripts/soak.sh --hours 1.5 --fault-minutes 18 --out docs/build/soak_rehearsal.json` (whole system with the web
server, one status client and one video client; 40 min of MEVA looped, a staged clip every 5 minutes).

| Measure | Result |
|---|---|
| Crashes; workers alive at the end | none; 6 of 6 (1 restart, the injected crash) |
| Staged events caught (fall / violence / suspicious) | 6/6, 6/6, 5/5 (clips partly used in training or validation: shows it keeps working, not accuracy) |
| False incidents on 0.63 h of unique normal footage | 1 posture alert, 1 suspicious "watch" (1.6 an hour each); no violence, no fall |
| Recovery: camera lost 60 s (twice) / frozen 30 s / worker crash / storage limit | 6.8 and 9.3 s / 1.6 s / 4.1 s / old evidence deleted (59 to 27 MB), stayed LIVE |
| Memory (resident), 10-minute medians | 2.8 GB at start, 3.40 GB at 20 min, 3.45 GB at 90 min; peak 4.2 GB |
| Decision delay, first / last fifth (median) | 0.43 / 0.42 s |
| Frames dropped before tracking | 5,044, mostly in one crowded video; no scoring window dropped |
| Power | battery 70% to 50%, about 13% an hour |

Limits: 1.5 h, not overnight; on battery; heat over many hours not seen; one camera; the storage limit was simulated
by lowering the setting, not by filling the disk.

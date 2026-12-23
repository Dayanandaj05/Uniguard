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

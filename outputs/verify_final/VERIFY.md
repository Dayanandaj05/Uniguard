# Final verification of the live build, 24 Dec (branch live-v2, code at da5f093)

Single-camera live prototype. Longest continuous run: **1.5 hours, on battery**. PASS means run in this build.
"Offline" means outgoing network blocked with a macOS sandbox profile (probed: an outside address refused, localhost
works). Wi-Fi itself was not switched off.

## Run again on the final code (24 Dec, about 04:40)
| Check | Result | How |
|---|---|---|
| All tests (incl. live failure cases, incidents, web API, browser controls) | PASS, 228 passed | `pytest -q` |
| Install check, offline | PASS | `scripts/verify_install.py` |
| Pinned package versions equal requirements-lock.txt | PASS | `pip freeze` |
| Both demo builds: weight hashes and warm-up, offline | PASS | `scripts/demo.sh --check` with demo and demo_new |
| Six clips x two configs against the Stage 0 baseline, offline | PASS, 0 differences | `scripts/regression.py` |
| Same again (repeatability) | PASS, 0 differences | |
| Live replay gives the same category as file analysis, offline | PASS, 12/12 | `scripts/live_parity.py`, live_parity.json here |
| Streamlit fallback: fall clip raises CRITICAL, no exception | PASS | headless Chromium, streamlit_smoke.png |
| Old open faults (fall during violence alert; repeated suspicious alerts; early red banner; deleted-video traceback; full path in errors) | PASS | `tests/test_stage0_bugs.py`, in the 228 |
| No token pattern in tracked files; no weight or video added by this build | PASS | `git grep`, `git diff --diff-filter=A demo-today`. 13 small model files under cache/ were already tracked before it |
| Tags demo-safe, demo-new, demo-today unmoved | PASS | a023c13, 6a4666d, 982bdfd |

Compared with the Stage 0 baseline: no difference in levels, alerts or scores (tolerance 0.005) for file analysis.
The display changes of this build (separate violence and distress states, one suspicious incident, banner waiting for
the event) were made before the baseline comparison was last run and do not change those clips' results.

## Measured earlier in this build (not repeated in the final pass)
| Check | Result | Where |
|---|---|---|
| Speed, 32 min on mains power | PASS: p95 0.68 s window end to decision (commit bffe3fc, before incidents were added) | RESULTS.md stage 2 |
| False alarms on 0.67 h normal footage, both configs | 0 violence, 0 fall, 2 posture, 2 suspicious watch | false_alarms_*.json |
| Stability 1.5 h with faults, on battery | PASS: no crash, 17/17 staged events, all faults recovered | soak_rehearsal.json |
| Review of uploads: normal, short, corrupt, 5 min, cancel | PASS | review_check.json |
| Scene model parity | PASS on 2 training videos (5 asked) | scene_parity.json |
| Fall candidates against the adoption rule | not adopted | fall_stage6.json |

## From the 23 Dec verification, not repeated (data and models unchanged)
Recomputed result tables, leakage and duplicate checks, pre-registration order, fresh-test-set status: see
outputs/verify/VERIFY.md, including its FAIL rows (15 RWF test clips share content with training; 1 UCF duplicate; no
test set is fresh).

## NOT RUN
| Check | Why |
|---|---|
| 6 h overnight stability test | Mac on battery (HUMAN_TODO 7) |
| Real webcam; real RTSP camera | the build does not open the camera (HUMAN_TODO 2, 3) |
| Real Telegram send | dry-run rule |
| Safari / WebKit | not installed |
| Wi-Fi switched off | network blocked by sandbox instead |
| Fresh clone or another machine | weights are not in git |
| Scene model parity on 3 more videos | not on this Mac (HUMAN_TODO 5) |
| Own filmed falls | not filmed yet (HUMAN_TODO 4) |
| Every Streamlit screen check of 23 Dec (only the smoke above) | the live screens are now the main interface |

## Failed or weak
- Falls, judged as the system runs: 66% caught, **28% false alarms** on CAUCAFall (the earlier 60% / 6% judged whole clips).
- Suspicious activity catches about half of cases; it only says "watch".
- Crowded scenes: few people detected, and tracking drops frames.

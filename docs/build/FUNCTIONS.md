# Proposed functions: status, proof, gap, acceptance test

Built from `CONTEXT.md` (the master context v2) sections 7, 8, 12, 13 and 18A, and from the code on branch `mission`.
Status values: PROVEN (passed on a locked real set; for plain software functions, passed its acceptance test in a real
run), PARTIAL (works, misses a target), SIMULATED ONLY, NOT WORKING, EXCLUDED. TODO marks a function not built yet;
no TODO may remain at the end.

| ID | Function | Source | Status | Proof | Gap | Acceptance test |
|----|----------|--------|--------|-------|-----|-----------------|
| F01 | Sliding windows (5 s, 2.5 s step, 16 frames) | CONTEXT 12 | PROVEN | `tests/test_live.py`, `src/live/windows.py` | none | unit tests; live replay scores every window |
| F02 | Person detection, tracking, pose (YOLOv8 + DeepSORT) | P3, 8 M1 | PARTIAL | `src/frontend/tracks.py`, E7/E8 summaries | a person who falls can get a new ID | IDs, boxes and keypoints in the live view |
| F03 | Violence detection | P1, 8 M2-M5 | PARTIAL | retrained 25 Dec: out-of-fold 77% caught at 1% false (Critical), 96% at 6.5% (EXPERIMENTS S3-V); previous model 88% / 2% on 300 unseen clips | retrained model not yet on an unseen set (Sprint 8) | Critical >= 70% at <= 1% false alarms out-of-fold |
| F04 | Motion-aware temporal attention (CATA) head | P1 | PARTIAL | RWF test AUC 0.873; no clear gain over plain attention | weaker than VideoMAE; kept as fallback | paper-1 comparison reported as measured |
| F05 | Fall detection | P2, 8 M6 | PARTIAL | CAUCAFall 66% caught / 28% false, GMDCSA 1,4 97% / 11% (5 s windows, development); optional video model 82% / 0% and 79% / 0% (S4-V, S4-R) | target 85% / 10% not met; forest drops to 36% at 5 fps | new places: >= 85% caught, <= 10% false, <= 1 per hour over 5 h |
| F06 | Crouching cue | P2 posture rules | SIMULATED ONLY | simulated 6/10, no extra (S5-A); real proxy P 0.12, R 0.27; off by default | no labelled real crouch footage | tested on labelled real crouch footage |
| F07 | Hands-over-face cue | P2 posture rules | PARTIAL | simulated 4/10 caught, 3 extra (S5-A); 0.5% false alarms on ordinary real activity | recall never measured on real clips | recall and false alarms on labelled footage |
| F08 | Abrupt arm motion / raised hands cue | P2 posture rules | PARTIAL | UTD P 0.48 R 0.92 (arm motion); raised hands unmeasured | low precision | recall and false alarms on labelled footage |
| F09 | Facial emotion cue | P2 | NOT WORKING | FER accuracy 0.67, AUC 0.43 on distress clips | no signal at CCTV face sizes | off by default unless it helps on real clips |
| F10 | Gender inference | P2 | EXCLUDED | decision 18 Dec, ethics and accuracy | none | absent from the code and interface |
| F11 | Suspicious activity / theft | P3, 8 M4 | NOT WORKING | 5 attempts (EXPERIMENTS S6): per-person model 0% caught in an unseen shop; best option (fixed sentences) 51% at 4% false alarms, threshold set on those clips; a trained video model reaches AUC 0.93 in its own shop and 0.63 to 0.67 in another | does not transfer to a new shop; experimental, off by default, never an alarm | unseen shop: >= 70% caught, <= 5% false |
| F12 | Crime categories (UCF-Crime subset) | P3, 12 | PARTIAL | Fighting and Assault shown as Violence: 98% of UCF training videos flagged vs 4% of normal ones (S3-U); Burglary/Shoplifting names unreliable | no per-window labels | name a category only where proven |
| F13 | Restricted-zone entry | SPRINTS 2 (new) | PARTIAL | CAVIAR lobby tuning clips: 103/123 entries, 36 false an hour (`outputs/experiments/2026-12-25_zone_rules/tune_inria.json`); locked Lisbon clips scored in Sprint 8; simulated logic test 80/80 | target 90% and <= 1 false an hour not met | >= 90% events, <= 1 false per hour |
| F14 | Loitering | SPRINTS 2 (new) | PARTIAL | same file: 6/7, 31 false an hour (13 minutes of video, so wide uncertainty); simulated logic test 11/11 | false alerts from broken tracks | >= 90% events, <= 1 false per hour |
| F15 | Presence outside allowed hours | SPRINTS 2 (new) | PARTIAL | unit tests `tests/test_rules.py`; same detection as zone entry | no real after-hours footage | >= 90% events, <= 1 false per hour |
| F16 | Object left behind | SPRINTS 2 (new) | PARTIAL | composited objects on MEVA: 19/24, 22 false an hour with removed (`2026-12-25_object_rules/tune_colour.json`); simulated logic test 11/12 | far from target; off by default | >= 90% events, <= 1 false per hour |
| F17 | Object removed | SPRINTS 2 (new) | PARTIAL | composited objects on MEVA: 19/24 (same file); simulated logic test 10/10 | far from target; off by default | >= 90% events, <= 1 false per hour |
| F18 | Fusion into one decision | 8 M7 | PARTIAL | learned fusion was worse on held-out falls, so per-module alerts | replaced, deviation stated | ablation reported; per-module path live |
| F19 | Alert levels with persistence, hysteresis, cooldown | P2, 12 | PROVEN | `tests/test_incidents.py`, `tests/test_stage0_bugs.py`, soak runs | none | unit tests and staged live events |
| F20 | Alert record (JSON) with scores and rule | 12 | PROVEN | `src/live/store.py`, `tests/test_live.py` | none | record holds time, category, level, track, scores, evidence |
| F21 | Attribution to a tracked person | P3, 12 | PARTIAL | heuristic; never scored against labels (E17 waited for labels) | accuracy unknown | labelled "heuristic"; no name when unsure |
| F22 | Evidence clip per alert | P3, 13 | PROVEN | `src/live/evidence.py`, soak runs | none | every alert has a playable clip |
| F23 | Suspect / person crop | P3 | PROVEN | crop on the live incident page for violence and falls (three demo-mode runs, 26 Dec); `tests/test_live.py` | no crop when nobody is tracked; the person is a heuristic choice (F21) | crop shown on the incident |
| F24 | Annotated video: boxes, IDs, skeleton, banner, timeline, reason | 13 | PROVEN | boxes, IDs, skeleton, zones, status banner, score timeline and reason seen in the live app (demo-mode screenshots, 26 Dec); `src/web/overlay.py` | none | screenshot shows each element |
| F25 | Reason text from real signals | 13, 18A | PROVEN | each of the 8 alert kinds raised in demo mode shows a reason built from its score or rule; rule alerts mark the object or zone (`tests/test_playlist.py`) | removed objects seen only in simulated clips | every alert has a reason built from measured values |
| F26 | Grad-CAM / heatmap | P3, 13 | PARTIAL | hiding the highlighted area lowers the score more than a random one, 144 training-folder fight clips (S7-F) | on 31% of clips it does not; not checked on unseen footage | hiding the highlight lowers the score more than random |
| F27 | Telegram notification | P2, 18A | PARTIAL | dry run, `tests/test_telegram_evidence.py` | real send never tried | full dry-run path; one-step real test documented |
| F28 | Operator review queue and dataset augmentation | P3, 13 | PARTIAL | verdicts stored (`/api/incidents/{id}/review`); export and candidate threshold (`scripts/export_reviews.py`, `tests/test_learning.py`) | never used on a real review set; no model retraining from reviews | export, train a candidate, compare, never auto-deploy |
| F29 | Camera setup: source, zones, hours, presets | SPRINTS 7 (new) | PARTIAL | zones, hours, object times, experimental switch and Quiet/Balanced/Sensitive in the app, saved per camera (`tests/test_sensitivity.py`, `tests/test_web_browser.py`) | source is chosen on the command line; presets measured on development clips only | saved per camera; presets show measured trade-off |
| F30 | Operator interface / dashboard | 8 M9 | PROVEN | `tests/test_web_browser.py`; 3 rounds of screenshots in the real app on 26 Dec, dark and light, 1280 and 1000 px, no browser errors | not tried by anyone but its builder | status read in 3 s; 3 screenshot rounds |
| F31 | Demo mode with licensed clips, offline | 13 | PROVEN | `scripts/demo_mode.sh`: 11 scenes (1 simulated, 1 missed theft, false alarms named), played three times with the model hubs switched off | clips are not in git; Wi-Fi itself was not switched off | runs with Wi-Fi off |
| F32 | Speed on this Mac | E8 | PROVEN | decision delay p95 0.65 s against a 2.0 s limit, two looped clips (S7-S) | not measured on a camera or over hours; tracker skips some frames | p95 under 2.0 s per 2.5 s step |
| F33 | Evaluation: accuracy, F1, AUC, ablations, false alarms per hour | 14, 18A | PARTIAL | `docs/RESULTS.md`, `outputs/experiments/` | 10 h normal footage test missing | Sprint 8 complete |
| F34 | Long-run stability | SPRINTS 8 | PARTIAL | 1.5 h run clean | 6 h never run; memory steps 2.6 to 3.5 GB | 6 h with faults, memory level |

Memory (F34): in the runs of 24 and 25 Dec the process rises in steps during the first ten minutes (when the alert,
heatmap and evidence paths first run) and then holds: 3.45 to 3.47 GB from minute 25 to 89 in one run; another swung
between 2.1 and 3.8 GB and ended near 3.0 GB. MPS memory stays at 1.2 to 1.4 GB. This looks like allocator caching and
not a leak, but only the 6-hour run can show it levels off.

# Proposed functions: status, proof, gap, acceptance test

Built from `CONTEXT.md` (the master context v2) sections 7, 8, 12, 13 and 18A, and from the code on branch `mission`.
Status values: PROVEN (passed on a locked real set; for plain software functions, passed its acceptance test in a real
run), PARTIAL (works, misses a target), SIMULATED ONLY, NOT WORKING, EXCLUDED. TODO marks a function not built yet;
no TODO may remain at the end.

| ID | Function | Source | Status | Proof | Gap | Acceptance test |
|----|----------|--------|--------|-------|-----|-----------------|
| F01 | Sliding windows (5 s, 2.5 s step, 16 frames) | CONTEXT 12 | PROVEN | `tests/test_live.py`, `src/live/windows.py` | none | unit tests; live replay scores every window |
| F02 | Person detection, tracking, pose (YOLOv8 + DeepSORT) | P3, 8 M1 | PARTIAL | `src/frontend/tracks.py`, E7/E8 summaries | a person who falls can get a new ID | IDs, boxes and keypoints in the live view |
| F03 | Violence detection | P1, 8 M2-M5 | PARTIAL | 300 CCTV clips (L3): 86% caught / 2% false (Potential), 60% / 0% (Critical, was 36%); 0.09 false an hour on 10.8 h (L7); `outputs/mission/regression_scfd.json`, `locked_meva_live.json` | Critical target of 70% missed; the set is on its second use | Critical >= 70% at <= 1% false alarms out-of-fold |
| F04 | Motion-aware temporal attention (CATA) head | P1 | PARTIAL | RWF test AUC 0.873; no clear gain over plain attention | weaker than VideoMAE; kept as fallback | paper-1 comparison reported as measured |
| F05 | Fall detection | P2, 8 M6 | PARTIAL | locked: HARE 5,739 CCTV clips 58% / 21% (L1), OOPS 818 accidents 64% / 25% (L2), 1.85 false an hour on 10.8 h (L7); optional video model 51% / 5% and 84% / 27%; `outputs/mission/locked_hare.json`, `locked_oops.json` | targets 85% / 10% / 1 an hour all missed; getting up is often taken for a fall; 42% caught at night | new places: >= 85% caught, <= 10% false, <= 1 per hour over 5 h |
| F06 | Crouching cue | P2 posture rules | SIMULATED ONLY | simulated 6/10, no extra (S5-A); real proxy P 0.12, R 0.27; off by default | no labelled real crouch footage | tested on labelled real crouch footage |
| F07 | Hands-over-face cue | P2 posture rules | PARTIAL | simulated 4/10 caught, 3 extra (S5-A); 0.5% false alarms on ordinary real activity | recall never measured on real clips | recall and false alarms on labelled footage |
| F08 | Abrupt arm motion / raised hands cue | P2 posture rules | PARTIAL | UTD P 0.48 R 0.92 (arm motion); raised hands unmeasured | low precision | recall and false alarms on labelled footage |
| F09 | Facial emotion cue | P2 | NOT WORKING | FER accuracy 0.67, AUC 0.43 on distress clips | no signal at CCTV face sizes | off by default unless it helps on real clips |
| F10 | Gender inference | P2 | EXCLUDED | decision 18 Dec, ethics and accuracy | none | absent from the code and interface |
| F11 | Suspicious activity / theft | P3, 8 M4 | NOT WORKING | 5 attempts (EXPERIMENTS S6): per-person model 0 of 182 in an unseen shop; pose model AUC 0.61 in a real store (L6, `outputs/mission/locked_poselift.json`); a trained video model AUC 0.93 in its own shop, 0.63 to 0.67 in another | does not transfer to a new shop; experimental, off by default, never an alarm | unseen shop: >= 70% caught, <= 5% false |
| F12 | Crime categories (UCF-Crime subset) | P3, 12 | PARTIAL | Fighting and Assault shown as Violence: 98% of UCF training videos flagged vs 4% of normal ones (S3-U); Burglary/Shoplifting names unreliable | no per-window labels | name a category only where proven |
| F13 | Restricted-zone entry | SPRINTS 2 (new) | PARTIAL | locked, unseen shopping centre (L4): 377 of 432 entries (87%); `outputs/mission/locked_lisbon.json` | target 90% just missed; 69 false an hour against 1 | >= 90% events, <= 1 false per hour |
| F14 | Loitering | SPRINTS 2 (new) | PARTIAL | locked, same place (L4): 60 of 74 long stays (81%); `outputs/mission/locked_lisbon.json` | target 90% missed; 40 false an hour against 1 | >= 90% events, <= 1 false per hour |
| F15 | Presence outside allowed hours | SPRINTS 2 (new) | PARTIAL | unit tests `tests/test_rules.py`; shown in demo mode; same detection as zone entry (L4: 87%) | no real after-hours footage exists; same false alerts as zone entry | >= 90% events, <= 1 false per hour |
| F16 | Object left behind | SPRINTS 2 (new) | PARTIAL | locked real bag clips (L5): 2 of 4; `outputs/mission/locked_bags.json`; simulated logic test 11/12 | 4 other alerts in 3.9 minutes (left and removed together); too few events; off by default | >= 90% events, <= 1 false per hour |
| F17 | Object removed | SPRINTS 2 (new) | PARTIAL | locked real bag clip (L5): 1 of 1; `outputs/mission/locked_bags.json`; simulated logic test 10/10 | one real event only; false alerts as F16; off by default | >= 90% events, <= 1 false per hour |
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
| F33 | Evaluation: accuracy, F1, AUC, ablations, false alarms per hour | 14, 18A | PROVEN | `docs/build/PREREG_FINAL.md` committed before scoring; `docs/build/FINAL_RESULTS.md`, `docs/build/final_table.md` (`scripts/mission_final_results.py`); 10.8 h of normal footage | intervals treat clips as independent; normal footage not hand-checked | Sprint 8 complete |
| F34 | Long-run stability | SPRINTS 8 | PARTIAL | 1.5 h run clean | 6 h never run; memory steps 2.6 to 3.5 GB | 6 h with faults, memory level |

Memory (F34): in the runs of 24 and 25 Dec the process rises in steps during the first ten minutes (when the alert,
heatmap and evidence paths first run) and then holds: 3.45 to 3.47 GB from minute 25 to 89 in one run; another swung
between 2.1 and 3.8 GB and ended near 3.0 GB. MPS memory stays at 1.2 to 1.4 GB. This looks like allocator caching and
not a leak, but only the 6-hour run can show it levels off.

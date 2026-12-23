# UniGuard build prompts: live version

Written 23 Dec 2026. Save as `docs/build/PROMPTS.md` in the repo.
Claude Code: run the stages in order, using the shared rules for every stage.

| Stage | Result | Daya's time (estimate) |
|---|---|---|
| 0 | Safe branch, baseline, open bugs fixed | 1.5 h |
| 1 | Live camera engine | 1.5 h |
| 2 | Keeps up in real time | 1 h |
| 3 | Sensible live alerts | 1 h |
| 4 | New operator interface | 2.5 h |
| 5 | "Review a recording" mode | 1.5 h |
| 6 | Better fall detection | 3 h, including filming |
| 7 | Overnight stability and false-alarm test | 1 h |
| 8 | Full verification, freeze, viva pack | 3 h |

Total: about 16 h. Short of time? Do 0, 1, 2, 3, 4, 7, 8 (about 11.5 h).

---

## SHARED RULES

**Permission.** Daya authorises this build. It replaces "wait for my OK" and "no new dependencies" in CLAUDE.md for this work only. Allowed new packages: fastapi, uvicorn, websockets, python-multipart, httpx (tests), playwright (tests). For anything else, use what is installed or log a request in HUMAN_TODO.md and continue.

**State.** Keep these files in `docs/build/` and commit them:
- `STATE.md`: finished stages, current step, next step, exact resume command, open problems.
- `HUMAN_TODO.md`: only things Daya must do, each with exact steps. Never block on it if other work is possible.
- `RESULTS.md`: measured results, each with its command and source file.

**The loop, for every step.**
1. Write down what "working" means as a check that can fail.
2. Build the smallest version that could pass.
3. Run it for real: tests, real video, real browser. Look at the screenshots.
4. Fix the root cause and repeat. After 3 failed attempts, record the evidence, take the simpler option and move on.
5. Commit, update STATE.md, start the next step.

At the end of a stage, act as a strict reviewer. Read the full diff, try to break the feature, fix what you find, re-run the full test suite, then tag `build-stage-N`. Continue straight to the next stage.

**Never.**
- Move or edit the tags `demo-safe`, `demo-new`, `demo-today`, or overwrite existing weights, results or configs.
- Run a model on the RWF-2000 or UCF-Crime test sets, or tune on them.
- Fake anything: no hard-coded scores, scripted alerts, invented metrics or placeholder numbers.
- Change .claude deny rules, print secrets, send a real Telegram message, or commit video, weights or tokens.
- Open the webcam on your own. Daya starts it. Test with files replayed as a camera.
- Add face recognition, identity or gender features.

**Code.** Small modules, type hints, short docstrings, comments that explain why. Daya must be able to explain every file in a viva.

---

## STAGE 0: Safe start and open bugs

Create branch `live-v2` from tag `demo-today`. Run pytest and all 6 demo clips, and save the scores and alerts as the regression baseline.

Fix the open items in `outputs/verify/VERIFY.md` section 3, each with a regression test:
1. A fall during an already-Critical violence alert must raise its own Distress alert. Violence and distress need separate alert states.
2. Suspicious alerts must not repeat for each new tracker ID. Use one incident per event, with a cooldown across IDs.
3. The banner must not turn red before the event happens inside the window. Mark the event time within the window.
4. A deleted video in an old run must show a clear message, not a traceback.
5. Error messages must not show full local paths.

Also update stale facts in CLAUDE.md, STATUS.md and README.

**Done when:** all five tests pass, and the 6 clips match the baseline except for differences you list and explain.

---

## STAGE 1: Live engine

Build `src/live/`, reusing the existing models and pipeline code. Do not copy or rewrite model logic.

- **Sources**, all with one interface: webcam index, RTSP URL, and a file replayed at real-time speed (optionally looped).
- **Separate workers** for capture, tracking, scoring, explanation and evidence saving. Use small fixed-size queues. When behind, drop the oldest frames and count them. Never let delay grow.
- **Windows** are 5 s with a 2.5 s stride, cut by real timestamps rather than frame counts, because camera frame rates vary. Preprocessing must match the file pipeline exactly.
- **Failures:** reconnect with increasing waits, detect frozen or black video, restart a crashed worker, shut down cleanly.
- **Evidence:** keep a short rolling buffer. Save about 5 s before and after an alert. Make heatmaps after the alert, in the background.
- **Storage:** a SQLite incident log. Delete old evidence by age and total size, with limits in the config.
- **Privacy:** listen on 127.0.0.1 only. Hide RTSP passwords in logs and UI. Record only incidents, not continuous video.
- **Status:** every update carries a timestamp and camera state. Missing or old data means OFFLINE or DELAYED, never Normal.
- **Start command:** `scripts/live.sh --source webcam:0 | rtsp://... | file:PATH`

**Done when:** each demo clip replayed as a camera gives the same category as the file pipeline (explain differences caused by window alignment). Tests must also cover a source that dies, freezes, changes frame rate or has no people. Add the webcam and phone-camera checks, including the macOS camera permission, to HUMAN_TODO.md.

---

## STAGE 2: Real-time speed

Measure first: time per stage, delay, dropped frames and memory, over 10 minutes of replay. Tracking was the slow part in the audit (about 4 s per clip), so confirm that before optimising.

Try one change at a time and keep it only if it helps:
1. Run pose on the Apple GPU (MPS), with warm-up and half precision where stable.
2. Process fewer frames for tracking.
3. Use a smaller pose input size.
4. Compare the DeepSORT appearance model with a lighter tracker.
5. Skip person models when nobody is in view. Violence scoring must still run.
6. Reuse work between overlapping windows.

After every change, check on non-test clips that alerts are unchanged and scores stay within a stated tolerance. If tracking changes alter fall features, recheck the fall threshold on tuning data.

**Targets:** processing under 2.0 s per 2.5 s stride for 95% of windows; an alert within 3 s of its window ending; no growing delay over 30 minutes, including once the Mac is warm.

**Done when:** targets are met, or RESULTS.md shows the best honest figure and the live screen displays the real delay. Include a before/after table.

---

## STAGE 3: Alerts that suit a live camera

- An incident opens, updates and closes. One event creates one incident, even if tracker IDs change.
- **Critical:** strong, persistent violence or a confirmed fall. **Potential:** weaker evidence. **Watch:** suspicious activity, because its live model catches only about half of cases. Watch never sounds an alarm.
- Each incident stores category, level, start, end, peak score, threshold, person ID ("heuristic attribution"), plain-language reason, evidence paths and model version.
- Operators can acknowledge, confirm or mark as false alarm. Reviews are saved, and never change a model automatically.
- Telegram: dry-run by default, one message per incident, with a rate limit.
- All settings live in `configs/live.yaml`, each with a comment.

Measure false alarms per hour for each category on normal footage not used to set thresholds. Always state the number of hours. If a category is too noisy, lower its level and record that. Do not hide it.

**Done when:** simulated streams prove one incident per event, correct recovery, no repeats, and overlapping violence and fall alerts.

---

## STAGE 4: Operator interface

Use FastAPI with a WebSocket for status and a simple video stream. Write the front end in plain HTML, CSS and JavaScript modules, with no build step and no internet needed. Keep the Streamlit app working as a fallback. Use the frontend-design and playwright plugins if installed.

**The user is a guard.** Within 3 seconds they must know: is everything okay, what happened, where, and what should I do?

**Screens**
1. **Monitor** (home): large live video; one clear status; the current incident with its reason and Acknowledge button; recent incidents; a 5-minute score timeline with threshold lines; camera name, time, delay and connection.
2. **Incidents:** filter by category, level and review state. The detail view has the evidence clip, key frame, heatmap, reason, scores and Confirm / False alarm buttons.
3. **Review recording:** upload a video, see progress, then jump to flagged moments.
4. **Performance:** accuracy per category read from result files, with dataset, clip count and protocol. Show only figures for the model and threshold in use. Offline results for other models go in a separate, clearly labelled section.
5. **System:** camera source, loaded models, worker health, speed, storage used, alert settings (read-only), and how each source paper is used.

**Look**
- A calm control room: neutral surfaces, one accent colour, strong type hierarchy, generous spacing. Dark by default, with a light theme for projectors.
- Red, amber and green mean alert status only, always with an icon and text.
- No gradients, glass effects, glowing borders, emoji, decorative charts or walls of identical cards.
- Fonts and icons are stored locally. Motion only draws attention to a new incident.
- Overlays: thin boxes and small ID labels, with toggles for skeleton, heatmap and face blur (region estimated from pose points).

**Behaviour**
- Design every state: starting, normal, Watch, Potential, Critical, camera offline, delayed, no people, no incidents, error.
- Keyboard: `A` acknowledge, `F` full screen, `M` mute. Sound is optional and off by default.
- Good contrast, visible focus and labelled controls. Works at 1280x720 and 1920x1080, and stays readable on a phone.

**Iterate at least 3 rounds.** Screenshot every screen and state at both sizes, list the 5 worst problems, fix them, repeat. Then run browser tests for every control, including refresh, disconnect and reconnect, two tabs, double-clicks and bad uploads.

**Done when:** all controls are tested, there are no console errors, offline is never shown as Normal, and every displayed number matches the backend or its source file.

---

## STAGE 5: Review a recording

Add the stronger UCF-Crime scene model (CLIP + VideoMAE) to the Review recording screen as a background job with progress and cancel.

- It scores the whole video in 32 segments. Show the overall result and highest-scoring segments. Call these "segments to review", not proven event times.
- Show violence and fall results from the normal pipeline beside it.
- Match its training preprocessing exactly, and prove it on at least 5 non-test videos.
- Take the threshold from the saved out-of-fold results, never from the test list.
- Label its offline result in full: 93.4% accuracy, 88.4% balanced accuracy, 78.7% recall, normal vs anomalous, UCF-Crime test list previously used.
- Keep it out of live mode. Do not let a recording job slow a running camera: queue it or refuse with a clear message.

**Done when:** normal, suspicious, short, long and corrupt files all behave correctly, and parity is shown.

---

## STAGE 6: Falls (maximum 2 working days)

Known problem: the stronger model reached 96% on new people in the same rooms, but flagged 106 of 136 people on normal surveillance footage. The live model catches 60% of falls.

1. Put exact filming instructions in HUMAN_TODO.md: fixed high camera, everyone consents, 20-30 minutes of normal movement (walk, sit, bend, kneel, lie down), about 20 staged falls onto a mattress, two or more places. Do not wait for it.
2. Study what those 106 false alarms have in common: small people, cut-off bodies, missing points, tracker jumps, sitting.
3. Split normal surveillance footage (MEVA) by camera into training, tuning and a held-out part. Do not look at the held-out part until the end.
4. Retrain with real normal footage as negatives. Add quality checks: enough visible points, a minimum person size, a stable track. Unclear poses count as "unknown".
5. Confirm a fall over time: upright, fast drop, then low for a moment.
6. Choose everything using grouped folds and tuning footage. CAUCAFall has been used many times, so call it development data.
7. When Daya's clips exist, split them by person and place. Use one part for tuning and score the other once.

**Replace the live model only if** it catches more falls than today's model and gives no more than 1 false alarm per hour on held-out normal footage. State the hours tested and the uncertainty. Otherwise keep the current model, document the attempt and move on.

**Done when:** there is an honest old vs new table and a recorded decision.

---

## STAGE 7: Overnight test

Write `scripts/soak.sh` and run it for at least 6 hours, overnight, with the Mac plugged in. Use looped normal footage as the camera, with staged event clips inserted at recorded times (non-test clips only).

- Record every minute: delay, speed, dropped frames, memory, queue sizes, worker restarts, disk use.
- Simulate faults on a schedule: camera lost, frozen video, worker crash, nearly full storage limit.
- Report: hours run, false alarms per hour by category on **unique** footage (looped repeats are not new evidence), inserted events caught, recovery time, memory trend and slowdown when warm.
- Fix what fails, then repeat for at least 1 hour.

**Done when:** there are no crashes, memory stays flat, every fault recovers, and limits are stated plainly.

---

## STAGE 8: Verify, freeze and prepare

1. Repeat every check in `outputs/verify/VERIFY.md` on the new version, plus the live, interface and overnight checks. Write `outputs/verify_final/VERIFY.md`. Checks not run are NOT RUN, never PASS.
2. Test from a clean start with Wi-Fi off, using one command.
3. Compare with the Stage 0 baseline and explain every difference.
4. Tag `final-candidate`. After this, only fix bugs.
5. Write `docs/viva/`:
   - `EXPLAIN.md`: each module in simple words, with why it was chosen.
   - `QUESTIONS.md`: 25 likely questions with honest answers, including the 75% to 96% change, reused test sets, why CATA did not cause the gain, falls, false alarms and limits.
   - `DEMO.md`: a 5-minute script using the live screen, plus a backup plan.
   - `NUMBERS.md`: safe figures with exact wording, and figures not to quote.
6. Record a backup demo video from replayed clips.

Call the result a "single-camera live prototype", with the hours it was tested.

**Final message to Daya:** which version to show, the start command, what works, what does not, items left in HUMAN_TODO.md, and 5 things to check by hand.

# DISTRESS SPRINT: finish by 05:00 IST, 28 December
I am on my phone. Decide everything yourself. The rules in SPRINTS.md still apply. Work on a new branch distress-sprint from mission-final. Never move the mission-final tag. Do not change the fall, violence, zone or theft models.

A. AUDIT (30 minutes). Reuse docs/build/DISTRESS_AUDIT.md if it exists, or write a short one: every non-fall distress sign in the code, its rule, threshold, test result and main mistakes; what paper P2 proposed; data already on disk; spare time per 2.5 s step. If the facts contradict this plan, change the plan and note why.

B. DATA (until about 18:00).
- On disk first: KTH (waving, running), UTD-MHAD, UP-Fall, OmniFall, MEVA and normal footage.
- Check contents, licence and access of VFP290K (people lying down), HuMoLs (motionless people), UMN or PETS 2009 (crowd panic), then search for more. If NTU RGB+D 120 needs a request, put it in HUMAN_TODO.md and do not wait.
- Real data with original labels only for testing. Lock whole datasets or places before tuning. Split by person and place. If no real data exists for a sign, use the existing Blender setup and mark it SIMULATED ONLY.
- Collect look-alikes: phone calls, scratching, stretching, tying shoes, sitting on the floor, sleeping, greeting waves, exercise, jogging.

C. BUILD, in this order. Get each one working before the next.
1. CALLING FOR HELP: one or both hands above the shoulders with repeated movement, or both arms held up, for a set time. Separate it from a short greeting.
2. PERSON DOWN, NOT MOVING: lying or slumped with little body movement for a set time, whether or not a fall was seen. Use posture and movement together. Allow marked rest areas such as beds or sofas. Join it with a fall alert for the same person instead of alerting twice.
3. PROTECTIVE POSTURE: curled up or crouched, or hands over face or head, held for a set time.
4. STAGGERING and PANIC RUNNING: only if real labelled data exists. For panic, prefer sudden speed changes in several people over one person running.
5. COMBINED LEVEL: a clear, explainable score per person using sign strength, duration and number of signs. One weak sign shows "Watch", never an alarm. Hidden or unclear body points mean "unknown", never "safe".
6. FACIAL EMOTION: only if everything else is finished by 00:00. Large clear faces only, off by default, never an alert on its own. Do not present it as knowing what a person feels.

Compare simple rules with a small temporal model on keypoints. Keep the simpler one unless the model is clearly better on real tuning data. Do not spend more than 90 minutes on one sign. Prefer saved keypoints and small jobs over large video training.

D. TARGETS on real footage from unseen people and places: at least 80% caught and at most 5% false alarms on clips for each sign, and at most 1 false alert an hour for all new signs together. A sign that misses its false-alarm limit is off by default or Watch only. Report misses honestly.

E. APP. Each sign needs an on/off switch, a duration setting, a plain reason such as "Both arms raised for 6 seconds", highlighted body points and an evidence clip. The operator sees one incident per person, not one per sign. Keep the current design. Check every new screen with screenshots. All default functions together must stay under 2.0 s per 2.5 s step.

F. TIMETABLE
- 01:00 freeze rules, models and thresholds. Commit docs/build/PREREG_DISTRESS.md.
- 01:00 to 02:30 score each locked set once. Measure false alerts per hour on normal footage, using saved tracks where possible. State the hours, and say if that footage was used before.
- 02:30 to 04:15 full pytest, live replay of every sign, browser checks, and a 30-minute stability run. Violence and fall results on the demo clips must be unchanged.
- 04:15 stop all changes. If a new sign causes trouble, switch it off rather than rush a fix.
If a usage limit costs time, drop work in this order: emotion, staggering and running, temporal model. Never drop the final checks.

G. FINISH by 05:00
- Tag the version distress-final if every check passes. Otherwise leave mission-final as the version to show, and say why.
- Add demo clips for the working signs, with licence and credit, marked "simulated" where true.
- Update FUNCTIONS.md, NUMBERS.md, EXPLAIN.md and DEMO.md. Add to QUESTIONS.md: how our distress detection differs from P2, why gender is excluded, why emotion is off, how signs are combined, how it was tested, and its limits.
- Write docs/build/DISTRESS_OUTCOME.md in at most 80 lines: start command, table of signs with data, caught, false alarms and status, what improved, what failed, numbers I may quote, what only I can do. Print it, push the branch, then create docs/build/DISTRESS_DONE.

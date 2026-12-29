# UniGuard cycles: always presentable, always improving

This replaces earlier plans. The data, test-set and honesty rules in SPRINTS.md still apply. Work alone. Run cycle after cycle until docs/build/PAUSE exists.

## Setup (once, first)
1. Branch `cycles` from tag demo-day. Never move existing tags or overwrite weights.
2. Make a separate SHOW copy: a git worktree in ./show (git-ignored), on tag demo-day, with links to weights and clips. Development never touches it.
3. Write and test three scripts in the project root:
   - show.sh: creates docs/build/PAUSE, suspends our local background jobs, starts the app from ./show, opens the browser. Works with Wi-Fi off.
   - pause.sh: creates PAUSE and suspends background jobs.
   - resume.sh: closes the shown app, continues background jobs, removes PAUSE, prints the text of docs/build/GOAL.txt.
4. Read DISTRESS_OUTCOME.md. List every distress sign as working, off or failed, and why.
5. Find my Stitch design in this project (search for recent html, png, zip or a stitch folder). Study every screen in a browser. If anything is missing, fill it in the same style.

## Every cycle (3 to 5 hours)
1. PICK the most useful unfinished items. Write each as a check that can fail.
2. BUILD, run on real video, look at it, fix the cause, repeat.
3. FREEZE for the last 45 minutes. No new features.
4. GATE. All must pass:
   - all tests; every demo clip 3 times from a cold start with the same result
   - every button and screen in light, dark, 1280x720 and 1920x1080, with no errors
   - works offline; no clip ends without an answer; keeps up in real time for 15 minutes
   - no earlier feature is worse, and false alerts have not risen on tuning footage
5. PROMOTE. If the gate passes, tag show-N, move ./show to it, start it once to prove it works. If it fails, leave ./show alone and fix the problem first in the next cycle.
6. RECORD in docs/build/SHOW.md, one phone screen: what the shown version does, what is new, demo steps, one sentence for each clip, numbers I may say, known limits. Update STATE.md, commit, push code only. Then start the next cycle.

## Order of work
Cycle 1, first presentable upgrade
- INTERFACE: match my Stitch design in our own HTML, CSS and JavaScript, with real data. Fonts and styles stored locally. No Results page. States: Starting, No alerts, amber alert, red alert, Camera offline. Clips are chosen from a menu or keys 1 to 5, separate from scores. Compare screenshots with the design and fix the 5 worst differences, 3 times.
- TIMING: check about once a second, first answer within 3 seconds, one steady alert per event, no flicker, always score the end of a clip. Use shorter opening windows only if validation supports them. Do not retrain violence for this.
- FALLS: I choose the optional fall model as default, old one as a switch. Note that I chose after seeing test results. Measure false alerts per hour.

Cycle 2, distress beyond falls
- Hands over face or head, crouching or curled up, calling for help, lying still. Each has a hold time, a plain reason, highlighted body points, and tests against look-alikes: phone call, scratching, tying shoes, sitting, exercise. Two weak signs together raise the level. Do not flag masks or scarves.
- Use real labelled footage where it exists. Otherwise Blender, marked SIMULATED ONLY. Lock a set of unseen people or places before tuning. Score it once per finished sign.
- A sign that is not reliable stays off, with the reason in SHOW.md.

Cycle 3, explanation and accountability
- Hide each person, then the top pair, and score again. Name whoever lowers the score most, with both pictures and scores. Compare with hiding random areas of the same size. If unclear, say "Could not tell who".
- Fall and distress reasons show the body position, how long it lasted and the limit.
- Each alert keeps times, score, limit, model version, settings, evidence checksum, reviewer, decision. Entries are added, never edited. Add an export.

Cycle 4, fewer misses
- People not boxed, small or overlapping people, night, compression, getting up mistaken for a fall, short fights in live mode, busy zones.

Cycle 5 onwards
- Rank what is left by benefit to a guard per hour. Improve the weakest detector, using mistakes on tuning data. Keep a change only if it beats the noise on real validation data without more false alarms.
- After 2 cycles without a real gain, stop tuning scores. Spend cycles on long stability runs, unusual videos, speed, clearer wording and simpler code. Never add risky features to look busy.
- Theft stays off unless it passes on a shop it never saw.

## Pause and limits
- Check for docs/build/PAUSE after every step. If it exists: stop at a safe point within 5 minutes, commit, write the exact next step in STATE.md, and end.
- On restart: read STATE.md, check git status, background jobs and Kaggle jobs, then continue the same cycle.
- Queue long Kaggle jobs before local work. Keep 3 GPU hours in reserve. Commit after every step, so a usage limit or power cut loses little.
- Put things only I can do in HUMAN_TODO.md and carry on.

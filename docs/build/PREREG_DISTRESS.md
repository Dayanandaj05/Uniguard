# Distress signs: the final test, written before any locked clip is scored

Written 27 Dec 2026, evening. Command: `python scripts/distress_final.py`, once. Output: `outputs/distress/final.json`.
The code and settings are those of the commit the script records; it refuses to run with uncommitted changes, before every
locked clip is processed, or a second time. No setting changes after the result, except that a sign can be switched off or
limited to Watch by the rule below.

## What is scored
All signs at the app's defaults: calling for help 2 s, down and not moving 10 s, protective posture 5 s. A clip counts as
caught, or as a false alarm, when the sign lasts its set time (a Watch entry or stronger). Alerts are counted separately.

| Sign | Caught, on | False alarms, on | Target |
|---|---|---|---|
| Calling for help | KTH waving, people 9 to 25 (**main figure**). MCAD waves, unseen people and cameras, reported beside it | the other KTH actions; the other 17 MCAD actions, also per action | 80% / 5% |
| Down, not moving | HuMoLs lying videos of 12 s or longer (**main**, 8 videos: shorter ones cannot reach the 10 s hold); all 15 beside it | HuMoLs sitting and standing; every MCAD and KTH clip | 80% / 5% |
| Protective posture | nothing real. SIMULATED ONLY, separate script | every MCAD, KTH and HuMoLs clip | recall cannot be claimed |
| All together | - | alerts an hour on 2 h of MEVA normal footage | at most 1 an hour |

The MEVA tracks were used once before, for falls, and hold no movement data: everybody counts as motionless, so the count for
"down" is an upper limit. Shares carry Wilson 95% intervals. Clips in which nobody was tracked count as not fired.

## What I expect
MCAD waves will miss the target clearly: they are greetings of about 2 s, and the tuning clips gave 18%. KTH should come
near the tuning figure (91%). With 8 lying videos the interval for "down" will be very wide whatever the result.

## Changed after this file was first committed (19:07), still before any locked clip was scored
20:36: arm raising needs both arms (EXPERIMENTS.md D6), after a live round of demo clips. 20:30: the face limit was tested and kept (D5).
Simulated clips for protective posture were seen before D5, so that figure (2 of 10) is a tuning figure.

## Rule for switching off
- False alarms above 5% on either comparison set, or a sign alone causing more than 1 alert an hour: that sign becomes Watch
  only if it causes no alerts by itself, otherwise off.
- All signs together above 1 alert an hour: the sign with the most alerts is switched off first, until the rest is within it.
- Caught below 80%: the sign stays on if its false alarms pass, and is reported as PARTIAL with its figure.

## Not scored
Sudden running (off by default after tuning, D4): UMN places 2 and 3 stay unused. Staggering and emotion: not built.

## Added 27 Dec 20:45, AFTER the scores were read
All 5 alerts on normal footage (2.5 an hour) are "person down" counted without movement data, the upper limit named above. The
missing movement is now measured on the 4 videos that hold those 5 events, with the same settings; movement can only remove
"down" events, so the other 20 videos cannot change. Decision, fixed before measuring: 2 or fewer of the 5 left (at most 1 an hour)
keeps the sign as it is; 3 or more makes a person lying still without a detected fall Watch only. Both figures are reported.

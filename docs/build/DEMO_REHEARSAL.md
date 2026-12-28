# Rehearsals of the staff demo, 29 December 2026

Three cold starts with the final clips (`outputs/demo_day/rehearsal_1.json` to `_3.json`, written by `scripts/demo_rehearse.py`).
Run 2 had network access blocked for the app; in run 3 the Monitor screen was open in a browser. "at" is seconds after the scene starts.

| Scene | Expected | Run 1 | Run 2, no network | Run 3, browser | Same |
|---|---|---|---|---|---|
| 1 Normal | nothing | nothing | nothing | nothing | yes |
| 2 Violence | Violence | violence (Critical) at 11.6 s | violence (Critical) at 11.6 s | violence (Critical) at 11.6 s | yes |
| 3 Fall | Distress | fall (Critical) at 19.2 s | fall (Critical) at 19.1 s | fall (Critical) at 19.2 s | yes |
| 4 Calling for help | Distress | Calling for help (Potential) at 6.0 s | Calling for help (Potential) at 6.0 s | Calling for help (Potential) at 6.0 s | yes |
| 5 Zone entry | Zone entry | entry (Potential) at 21.6 s | entry (Potential) at 21.1 s | entry (Potential) at 21.1 s | yes |
| 6 Missed fall | nothing | nothing | nothing | nothing | yes |

Whole round: 308 s, 308 s, 308 s.

## What went wrong before, and was replaced
- A bus fight also raised a Critical fall alert. Replaced by a street fight that raised Violence only.
- Two waving clips (KTH persons 9 and 10) did not alert every time. Cause: a bug in `src/person/signs.py`, class `Lifts`. An arm is
  measured from where the hand is when the person is first seen; from middle height a normal swing never reaches the needed distance, so that
  arm is never counted. Not fixed here (no rule changes before the demo). Person 24, third take, alerted from all 30 starting moments and
  under 60 patterns of dropped frames in a replay, and in 8 of 8 live jumps. Fixing the bug needs the sign figures measured again.
- With a game running (Roblox), decisions came 6 to 8 s late instead of about 1 s.

## Misuse tried
Double click on a scene, six fast clicks, five refreshes, double reset, key presses, a scene number that does not exist, restart in the middle
of a clip, Ctrl+C, a missing clip, a busy port, a text file and a fake .mp4 in Review recording: a plain message or the expected scene each time,
no browser error, no worker restarted.

In run 3 the status said "Decisions are late" for a moment after the fight alert, while the heatmap was drawn.

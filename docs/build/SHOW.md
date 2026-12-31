# UniGuard: what is being shown (show-8, 31 December)

**Start:** `cd ~/unigaurd && ./show.sh` (Wi-Fi may be off). Stop: Ctrl+C. Back to building: `./resume.sh`.

**What it does.** Watches one camera and warns about violence, falls, calling for help and entry into a marked area, with the
reason and pictures.

**New in this version**
- New screens from your design: Live and Incidents, light and dark. No results page.
- First answer about 2.5 s after a video starts (was about 6 s). Violence is looked at after 2 and 3 s; falls still after 5 s.
- The end of each clip is judged too.
- Falls use the video fall model (you chose it after seeing test results). Old model: `scripts/live.sh --fall-model keypoints`.

**Demo steps.** Start, press F, then keys 1 to 5 (or the menu). Then press **Open incident**, then **Incidents**.

| Key | Clip | One sentence to say |
|---|---|---|
| 1 | Normal | "It stays quiet on ordinary activity, and says it can still miss things." |
| 2 | Violence | "After a few seconds it turns red: two looks in a row agreed. It then tests who, and here admits it cannot tell." |
| 3 | Fall | "A model looks at the picture and at the people, and says possible fall." |
| 4 | Calling for help | "A simple rule: arms raised and lowered again and again." |
| 5 | Zone entry | "I marked the door; someone walked in. This needs no training." |

**Numbers you may say** (judged clip by clip, `docs/viva/NUMBERS.md`)
- Violence, 300 CCTV clips from another source: **92%** right, **86%** of fights caught, **2%** false alarms.
- Falls, 5,739 CCTV clips: **51%** caught, **5%** false alarms. Not solved. **No** false fall alert in 10.8 hours of normal video.
- Calling for help with both arms: **67 of 68**, plain background (second use, after the fix; first 66).

**Distress signs**
| Sign | State | Why |
|---|---|---|
| Fall | working, weak | misses about half on CCTV |
| Calling for help, both arms | working | tested on an easy, plain background |
| Calling for help, one short wave | failed, ignored | 3 of 80; short waves are mostly greetings |
| Person down, not moving | working, weak | 3 of 8; misses people seen from above or end-on |
| Hands over face or head | on, simulated test only | no real clips exist |
| Crouching alone | off | looks like sitting |
| Sudden running | off | 0 of 2; the tracker loses runners |
| Staggering | not built | no open labelled video |
| Facial emotion | off | no better than chance |

**New since show-1.** The body points behind a distress sign are lit in amber. For violence, each followed person is hidden
and the picture scored again: somebody is named only if that lowers the score clearly more than hiding other areas, otherwise
"Could not tell who" (on 139 flagged validation fight clips it named somebody in 41). Every change to an incident is kept in a
history that cannot be edited; "Export record" gives the alert with its limit, model, settings, evidence checksums and reviewer.

Show-3 also answers "who" about 8 s after the alert, and takes any video you upload (tried: portrait, tiny, 4K, black, noise,
2 pictures a second, broken files).

Show-4: a distress alert also says how long the sign must last. A 2-hour run with a lost camera, frozen picture, crash and
full storage recovered from all four and caught 23 of 23 staged events.

Show-5: the banner on evidence clips is in plain words (what, how serious, who), with no model names.

Show-6: a violence Telegram message names no one (it goes before the hiding test); the banner says "(best guess)".

Show-7: with a real camera, the System page works again (it was broken) and Review recording words flagged moments
plainly.

**Reliability, 31 December (measured on show-7, before the wave fix).** Six hours on looped footage: 71 of 71 staged events caught, 12 of 12 faults
recovered, 0.9 s a decision from first hour to last, memory flat. 50 clip switches, all right. Five fresh starts, and five with
the Mac kept busy: every clip alerted (help within 10 s, others within 11 s). Say this about reliability, not accuracy.

Show-8: a wave that starts with the arm half raised is now counted (your decision); 67 of 68 on the clips kept aside.

**Known limits.** Close other programs before showing. Once, on a busy Mac, the calling-for-help clip was still at "Watch"
after 14 s (not seen again in ten starts). If that happens, press 4 to play it again. On 32 waving tuning clips
it alerts on 28 at full tracking rate and 26 at about 4 frames a second. Dark, heavily compressed and low-resolution copies of 256 validation clips lost no violence recall (optimistic: same kind of footage as training). The hiding test shows what moves the score, not who did something; the demo fight clip ends "Could not tell
who". Exercise such as jumping jacks looks exactly like calling for help. Sitting on the floor with a hand at the face reads as a protective posture. Demo clips were chosen to work and prove nothing about accuracy. Theft is off (failed in a new shop). Never
tested on your own camera. Telegram is a practice mode. Person numbers can change when someone is lost and found again.
Decisions are made every 2.5 s, not every second: one decision costs about 0.9 s on this Mac.

**Checks passed before promotion (29-30 Dec).** 357 tests (show-8); 15 minutes live with nothing late (31 Dec); five clips from 3 cold starts, 15 of 15 right; 2 hours live without
falling behind (1.0 s a decision, 95% within 1.6 s); no new false alerts at 160 stream starts on normal footage; both themes at
1280x720 and 1920x1080.

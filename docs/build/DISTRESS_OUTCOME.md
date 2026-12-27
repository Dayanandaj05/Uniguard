# Distress sprint: outcome (27 to 28 December 2026)

**Start it:** `cd ~/unigaurd && git checkout distress-sprint && scripts/demo_mode.sh --loop`, then http://127.0.0.1:8700.
Your own camera: `scripts/live.sh --source webcam:0`. Switches and times: Camera setup, "Distress signs".

## The signs
Tested once on people and cameras kept aside (`PREREG_DISTRESS.md`, `outputs/distress/final.json`).

| Sign | Tested on | Caught | False alarms | Status |
|---|---|---|---|---|
| Calling for help, both arms | KTH: 17 new people, plain background | 66 of 68 (97%) | 0 of 203 clips | on; target met on an easy set |
| Calling for help, short waves | MCAD: 10 new people, 2 new CCTV cameras | 3 of 80 (4%) | 3 of 672 clips (0.4%) | ignored on purpose: 2 s greetings |
| Person down, not moving | HuMoLs: lying videos of 12 s or longer | 3 of 8 | 2 of 86 clips (2.3%) | on; catch target missed |
| Protective posture | no real clips exist | unknown; 2 of 10 SIMULATED | 2% or less of clips | on, a quiet Watch entry at first |
| Sudden running | UMN, tuning video only | 0 of 2 | not measured | off, experimental |
| Staggering | no open labelled video | - | - | not built |
| Facial emotion | earlier test, December | no better than chance | - | off |

**All signs together: 0.5 false alerts an hour** (1 in 2.0 h of normal footage; limit 1). That footage was used once before. The first
count was 2.5 an hour, because the saved data had no movement; the way to decide was committed before measuring it.

## Final checks (27 Dec, all passed)
315 tests, browser checks included. All 14 demo scenes and every working sign played live (covered face: a simulated clip). Violence
and fall scores on the six demo clips identical. 30 minutes without stopping, 3 of 3 faults recovered, 5 of 5 staged events
caught. Decisions: 0.9 s in the middle, 95% within 1.1 s. Performance, setup and incident screens looked at.

## What improved
- Each person gets one level from all their signs, with a plain reason and seconds, highlighted body points and a clip.
- Lying still after a fall is added to the fall's incident and makes it Critical, instead of a second alert.
- Hidden body points count as unknown. Beds and sofas can be marked as places where lying is expected.
- The same signs run on recordings. Every sign has a switch and a time.
- Decisions in a crowd (15 to 20 people) came 5 to 8 s late with the new fall model; now 1.4 to
  1.8 s, with single ones up to 2.7 s (EXPERIMENTS.md D8).

## What failed or is weak
- **Person down** misses people filmed from above or end-on (0 of 4). From the side it caught 3 of 4.
- **One-hand waving** needs a hand clearly above the shoulder for 2 s. Short calls for help are missed.
- **Crouching** alone looks like sitting (10 to 42 false reports an hour), so it is not a sign.
- **Sudden running:** people in the small crowd video are lost by the tracker once they run.
- A small learned model caught more short waves but fired about 60 times an hour on normal footage, so the rules stayed (D1).
- In the 30-minute run the older "lying down for 3 s" rule, part of fall detection, raised one false alert.
- In a crowd the tracker still skips about half of the frames.

## Numbers you may quote
Use the exact wording in `docs/viva/NUMBERS.md`. In short: 66 of 68 calls for help with both arms "on a plain background"; 3 of 8
lying videos; 0.5 false alerts an hour "in 2 hours". Never quote tuning figures or a detection rate for covered faces.

## What only you can do
1. Try the signs in front of your own camera: raise and lower both arms, lie down for 15 s, hold your hands over your face.
2. Film a few people doing this from a high corner: person down needs it most.
3. Ask for NTU RGB+D 120 (staggering, chest pain) and VFP290K (people on the ground): `HUMAN_TODO.md`, item 9.
4. Before showing clips in public, check the licences: KTH and MCAD are non-commercial.

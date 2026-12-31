# Figures that are safe to quote, with the wording to use

All in the first table come from footage kept aside until every model and threshold was fixed (`docs/build/PREREG_FINAL.md`,
results in `docs/build/FINAL_RESULTS.md`, 26 Dec). Quote these first.

| Topic | Say exactly this | Source |
|---|---|---|
| Calling for help | "On 17 people it had never seen, it caught 67 of 68 clips of people raising and lowering both arms, 99%, and none of 203 other clips." Add: "I fixed a start-of-wave bug after the first scoring (66 of 68), so this is a second use of those clips." Always add: "One person at a time on a plain background: an easy test." And: "It ignores short greeting waves: 3 of 80 were reported." | outputs/distress/final_lifts_fix.json (first scoring: final.json) |
| Person down, not moving | "3 of 8 videos of motionless lying people were caught, and 2 of 86 videos of people sitting or standing were flagged. It misses people seen from above or end-on." Too few videos for a percentage. | same file |
| False alerts of the distress signs | "In 2 hours of normal footage the three signs raised one false alert, 0.5 an hour, and two quiet Watch entries." Add: "That footage had been used once before, for falls." The first count, without movement data, was 2.5 an hour. | outputs/distress/final_movement.json |
| Violence | "On 300 CCTV clips from another source, 86% of fights score above the possible-violence threshold, with 2% false alarms. 60% score above the top threshold, with no false alarms." Add: "Each two-second clip is judged alone. The live app waits for two windows in a row, so a very short fight can be missed; that share was not measured." If asked: it is the second use of that set, the first by this model. | outputs/mission/regression_scfd.json |
| Falls, CCTV | "On 5,739 clips from four CCTV cameras, 51% of falls are caught with 5% false alarms. My target was 85% and 10%, so falls are not solved." Add: "I chose this model after seeing these results. It was frozen before the test, so the figures describe it, but they do not prove the choice." | outputs/mission/locked_hare.json |
| Falls, poor picture (earlier fall model only; the present one was not run on these copies) | "When I made the picture dark, noisy and compressed, falls caught dropped from 19 to 10 of 20 clips." Development clips: quote only the drop. | outputs/mission/webcam_falls.json |
| Falls, real accidents | "On 818 videos of real accidents, filmed by hand: 84% caught, 27% false alarms." (first read of that set by this model; the set had been used once before) | outputs/mission/locked_oops.json |
| Earlier fall model (a switch) | "The earlier fall model gives 58% and 21% on the CCTV clips, and 64% and 25% on the accident videos." | same two files |
| False alarms an hour, present fall model | "In 10.8 hours of normal footage from three cameras, the present fall model raised no false fall alert; the earlier one raised 20." Add: "With no alert in 10.8 hours, the true rate is probably below 0.34 an hour." And: "It was the second use of that footage, and the footage was not hand-checked." | outputs/mission/meva_video_fall.json |
| False alarms an hour, whole app | "At least 2 in those 10.8 hours, about 0.2 an hour: one for violence, one for hands at the face." Say "at least": only 23 of the 132 videos were replayed in the live app. The later distress signs are not in it; they have their own figure. | same file |
| False alarms an hour, earlier fall model | "With the earlier fall model, in 10.8 hours of normal footage from three cameras, the whole app raised 1.9 false alerts an hour: 1.85 for falls, 0.09 for violence." The footage was not hand-checked. | outputs/mission/locked_meva_live.json |
| Zones | "In a shopping centre it had never seen, 87% of 432 zone entries and 81% of 74 long stays were caught, with 69 and 40 false alerts an hour. Useful in quiet places, too noisy in busy ones." | outputs/mission/locked_lisbon.json |
| Objects | "2 of 4 bags left behind and the 1 removed bag were caught, with 4 other alerts in 4 minutes. Too few events for a percentage." | outputs/mission/locked_bags.json |
| Theft | "It does not work in a new shop. The per-person model caught none of 182 staged clips, and five other attempts did not carry over. It is experimental and off." | outputs/experiments/2026-12-25_locked/shop.json; EXPERIMENTS.md S6 |
| Stability | "It ran for 6 hours without stopping. I injected 12 faults, such as a lost camera, and it recovered from all of them. Memory did not grow." On recorded footage, not a camera. | outputs/mission/soak_6h.json |
| Stability, latest version (show-7, 31 Dec) | "In a second six-hour run it caught all 71 events I staged, recovered from 12 injected faults, and took 0.9 seconds a decision from the first hour to the last." On recorded footage, not a camera; the staged clips were chosen to work, so this is not accuracy. | outputs/cycles/soak_6h.json |
| What it is | "A single-camera live prototype." | |

## Older figures, still correct with their wording
| Topic | Say exactly this | Source |
|---|---|---|
| Paper 1 reproduction | "Our reproduction of paper 1's design scores 75.2% on the 400 RWF-2000 test clips." | configs/demo_results_new.json |
| Violence, earlier version (demo-new) | "96.0% accuracy on the same clips; a test set that had been used before." The version now in use was not scored on it. | same; outputs/verify/VERIFY.md |
| Speed, present version | "In a live demo round a decision came 0.9 seconds after each window ended, and 95% came within 1.1 seconds." Add: "In a crowd of 15 to 20 people it takes up to about 2 seconds and skips half of the frames." | outputs/distress/demo_round3.json; EXPERIMENTS.md D8 |
| Speed, earlier fall model | "0.65 s, 95th percentile, two looped clips" | EXPERIMENTS.md S7-S |

## Do not quote
- 96% as the figure of the system in use, or as "unseen".
- 80% / 0% for falls (CAUCAFall, on the Performance screen) as the main figure: a development set.
- 66% / 28% or 60% / 6% for falls (CAUCAFall) as the main figure: a development set. 96% for falls: a model not in use.
- 51% / 4% for the theft watch: its threshold was set on the clips it was measured on.
- Any figure for protective posture (hands over the face) as detection: it was only tried on ten simulated clips.
- 94% or 91% for calling for help: tuning clips.
- Percentages from simulated clips, from demo mode, or from staged events in the stability test as accuracy.
- "State of the art", "better than the published 94%", 99.2% on RLVS as a comparison with paper 1.
- Anything as tested on your own camera: nothing was.

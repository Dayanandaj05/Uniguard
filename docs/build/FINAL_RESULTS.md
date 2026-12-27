# Final evaluation, in the order it was scored (rules: PREREG_FINAL.md)

**L3 Surveillance Camera Fight** (`outputs/mission/regression_scfd.json`; second read of the set, first of this model; 150
fights, 150 not). Potential: 86.0% caught [80, 91], 2.0% false alarms [0, 4], accuracy 92.0%, AUC 0.970. Critical: 60.0%
caught [52, 68], 0% false alarms. Without 38 look-alikes of training clips: 86.2% / 1.4% and 60.2% / 0%.
Previous model: 88% / 2% and 36% / 0%. So Critical nearly doubled, Potential is the same within the noise, and the
70% Critical target is missed. Violence is PARTIAL by the status rule.

**L5 Bags** (`outputs/mission/locked_bags.json`). Left: 2 of 4 caught. Removed: 1 of 1. Four other alerts in 3.9 minutes.
Scorer fault, disclosed: the first output read no labels, because "leaving object" is stored as a role and not as a
context. Only the reading of the truth was corrected, after the alerts were visible; the saved alerts were scored again,
nothing was re-run (first output kept: `locked_bags_truth_misread.json`).

**L6 PoseLift** (`outputs/mission/locked_poselift.json`). "Unusual for this camera" on poses: frame AUC 0.61, 16% of theft
frames at 5% of normal frames. The same as on the development shop (0.61). Weak in a real store too. The set runs at 15
frames a second and the script assumed 30, so its windows span 3.2 s instead of 2 s, in training and test alike.

**L4 CAVIAR Lisbon** (`outputs/mission/locked_lisbon.json`; 52 videos, 0.81 h, zones drawn before scoring). Entries: 377 of
432 caught (87%), 56 false (69 an hour). Staying 8 s: 60 of 74 caught (81%), 32 false (40 an hour). Corridor view: 243/264
and 47/55; front view: 134/168 and 13/19. Close to the tuning place on catches, far from 1 false alert an hour.
Fault, disclosed: the first scoring silently left out 15 videos (alphabetically the last ones), because the small files
that link a video to its annotations had not been written for them. That output read 90% and 87%
(`locked_lisbon_37of52.json`). The links were added, each checked against the frame count, and all 52 pre-registered
videos scored from the same saved tracks. The full set is the result; it is the lower of the two.

**Change after these results (27 Dec).** Daya made the optional video model the default after reading them, against the rule
fixed beforehand. Everything below was written before that: "live" means the earlier fall model, "optional" the present
default. The figures stand; the choice is not confirmed by them (EXPERIMENTS.md S10-F).

**L1 HARE** (`outputs/mission/locked_hare.json`; all 5,739 clips, 1,038 falls, 4 CCTV cameras, none failed).
| Model | Caught | False alarms | Walking | Sitting | Getting up | Getting down | Day | Night |
|---|---|---|---|---|---|---|---|---|
| Live (keypoint forest) | 57.9% [55, 61] | 21.4% [20, 23] | 16% | 8% | 41% | 27% | 60% / 21% | 42% / 23% |
| Optional video model (off) | 51.3% [48, 54] | 4.7% [4, 5] | 5% | 1% | 4% | 12% | 51% / 4% | 51% / 7% |
Both miss 85% / 10%. The live model confuses getting up with falling, and weakens at night. The video model raises under
a quarter of the false alarms for 7 points fewer falls. On hand-held OOPS videos the picture is reversed (it catches
more, with similar false alarms), so neither is better everywhere. The default does not change, as fixed beforehand.
Intervals treat clips as independent; clips from the same actor and camera are not, so the true ones are wider.

**L2 OOPS-Fall** (`outputs/mission/locked_oops.json`; second read, 818 hand-held accident videos: 741 falls, 77 without).
Live model: 64.2% caught [61, 68], 24.7% false alarms [16, 34]. The first read gave 64.0% and 24.7%; the model is the same.
Optional video model (off, first read here): 84.3% caught [82, 87], 27.3% false alarms [17, 38]. It catches 20 points
more; false alarms look alike, but 77 clips are too few to separate them. It stays off, as fixed beforehand.

**L7 MEVA, whole live app** (`outputs/mission/locked_meva_live.json`; 132 files, 10.81 h, 3 cameras, real speed, 720p,
default settings). 21 alerts, 1.94 an hour [1.20, 2.97]: 20 falls (1.85 an hour [1.13, 2.86], all Critical) and 1 possible
violence (0.09 an hour [0, 0.52], score 0.55). 14 of the 21 come from one camera (G639). A further 24 fall entries
stayed at the silent Watch level and are counted apart, as fixed beforehand. The fall limit of 1 an hour is missed, the
violence limit is met. The footage was not hand-checked. No worker restarted; memory peaked at 2.6 GB in the first hour
and 2.7 GB in the last (the app was restarted once, between the two parts); slowest decision 2.6 s. 49 of 15,364 windows
(about 2 minutes) were not scored; those looked into were an almost motionless scene taken for a frozen picture.

**Live against file analysis** (`outputs/mission/locked_parity.json`; 6 Lisbon and 4 MEVA videos, seed 42). Same violence
and fall alerts on 10 of 10, and violence scores within 0.004 (limit 0.02). This is weak evidence about alerts: none of
the ten videos raised one in either mode, and no fall score reached its threshold, so fall scores were not compared.
Live-only silent notes ("possible fall, uncertain") were first counted as alerts, which gave 9 of 10; the saved results
were re-counted without them. Earlier replays of demo clips with alerts matched on 12 of 12 (`docs/build/live_parity.json`).
Zones: live mode joins repeated entries into one incident (one video: 21 rule events, 1 incident), so a watcher sees fewer
alerts than the hourly rates of L4 suggest. In one video live reported a long stay that the file check did not.

**MPEG fault (file analysis only).** The live-against-file check crashed on its first CAVIAR `.mpg`: OpenCV reports a
wrong length for MPEG files, so too few windows were planned. Fixed in `src/common/video.py` for MPEG files only. The
six demo clips give the same scores and alerts as before with both model sets (0 differences). No scored set used this path.

**Running notes.** The first Kaggle runs of L1 and L2 (`m-hare`, `m-oops`) stop before the first clip: the detector's
weights were not fetched. Fixed with a check that the file is the frozen one; relaunched as `m-hare2` and `m-oops2`.
L7 starts while its last files are still downloading; the runner now ignores half-written files. Order of play and
scoring are unaffected.

**Stability, 6 hours.** 6.0 hours on 27 Dec, on mains power, with nothing heavy beside it (`outputs/mission/soak_6h.json`): ended cleanly. 12 faults
were injected (camera lost, frozen picture, crashed worker, nearly full storage; three of each) and all 12 recovered, in
9.2 s at most. Memory fell from 3.2 to 2.9 GB on average (peak 3.6 GB), so no leak shows. A decision takes 0.42 s
(median) after the window ends, the same at the start and at the end; the slowest took 1.3 s. No window was lost.
About 2.5% of the frames (16,421) skipped tracking. They come in bursts at the same places of one recording (MEVA
G421), where tracking takes 50 to 75 ms a frame, probably because more people are in view (not checked). The scoring
of windows was not affected. Limit: a scene that stays that busy would lose tracking frames all the time.
Staged events put between the normal footage: 35 of 35 fights and 35 of 36 falls raised an alert. The missed fall ended one
second before a planned camera cut. These are the same few demo clips repeated, so this shows steadiness, not accuracy.
The normal footage (0.63 h, replayed) gave 2 fall alerts and 1 silent Watch note; 10.8 h (L7) is the figure to use.

**Every control, in the real app** (`scripts/mission_controls.py`, `outputs/mission/controls.json`): 48 checks in a headless
browser with the frozen models, 0 failed. The first run showed 5 failures; all 5 were the test script using a
function the app's security policy forbids. By looking at the screens, five wording faults were found and
fixed: a missing model file gave a technical message; the Performance introduction said all sets had been used before; the sensitivity figures did not say they come from development
clips; the heatmap switch did not say it shows for about ten seconds only; the blur switch did not say that it covers
only people being followed. No model, threshold or scoring code changed.

**What the violence figures do not show.** L3 judges each clip of about 2 seconds alone: "caught" means its score passed the
threshold. The live app alerts only when two windows in a row pass (`configs/alerts.yaml`), so its alert comes about 2.5 s
later and a very short fight can be missed. How many was not measured. Earlier texts said these fights "raise an alert";
that was corrected on 27 Dec. Falls alert on one window, so their figures do not have this gap.

**Webcam-like picture quality.** Copies at 640x480 at most, 15 frames a second, with noise, 15% darker and strongly compressed.
Set-up committed before each run; described only, nothing was tuned.
- Live, 16 videos (`outputs/mission/webcam_quality.json`: the ten of the live-against-file check and six demo clips): the same
  kinds of alert on 14. One long stay and one staged fall were lost. Violence scores moved by 0.013 at most. Fifteen of
  the 16 have no violence or fall alert either way, so this says little about those.
- Because a fall was lost, 40 tuning clips were compared (`outputs/mission/webcam_falls.json`): falls with an alert went from
  19 of 20 to 10 of 20; normal clips with an alert stayed at 2 of 20. The model was trained on these clips, so only the drop
  counts. **A dark, noisy or strongly compressed picture can halve fall detection.** On the one clip looked into, no single
  fault caused it (each alone: still detected), only several together.

**Clean start.** A fresh copy of the repository (tag sprint-8) with only the files of `scripts/pack_private.py` starts demo mode with
one command, answers after 7 seconds, raises alerts with evidence, and reviews a recording. The test showed that the
backup script left out the model for whole recordings and the fall models of the optional modes; both were added.

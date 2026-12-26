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

**Running notes.** The first Kaggle runs of L1 and L2 (`m-hare`, `m-oops`) stop before the first clip: the detector's
weights were not fetched. Fixed with a check that the file is the frozen one; relaunched as `m-hare2` and `m-oops2`.
L7 starts while its last files are still downloading; the runner now ignores half-written files. Order of play and
scoring are unaffected.

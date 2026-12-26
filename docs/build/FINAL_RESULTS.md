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

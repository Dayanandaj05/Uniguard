# Outcome of the UniGuard mission

## Start it
    cd ~/unigaurd && git checkout mission && scripts/demo_mode.sh --loop              # demo, no network needed
    scripts/live.sh --source webcam:0                                                 # your camera

Then open http://127.0.0.1:8700. Weights and demo clips are not in git: `python scripts/pack_private.py` copies them.
**No footage from your own camera was tested.** Everything below comes from public datasets.

## In one paragraph
Violence detection works well on new CCTV clips. Fall detection works, but not well enough: on CCTV it misses about half of
the falls, with few false alarms (5% of clips). Zones, long stays and left objects work as rules, but alert too often in
busy places. Theft detection does not work in a new shop and is off. The app itself is stable, explains every alert,
and says honestly on its Performance screen what each function can be trusted with.

## Every function
34 functions, each with its proof, in `docs/build/FUNCTIONS.md`: 12 proven, 18 partial, 2 not working, 1 simulated only, 1 excluded.
"Proven" for a detector means it met targets written down before the test. No detector met all of its targets.

## Changed after the test: the fall model
On 27 December, after seeing the results below, Daya made the video fall model the default. The rule written before the
test said it would stay off, so this is a choice made on test results: the figures describe the model, which was frozen
before the test, but do not prove the choice. It gives up 7 points of falls caught on CCTV for under a quarter of the
false alarms. The earlier model is a switch: `scripts/live.sh --fall-model keypoints`. The tag `mission-final` still
holds the version with the earlier model as default.

## Old against new, on footage kept aside
Written by `scripts/mission_final_results.py` from the result files. Intervals are 95% and treat clips as independent.

| Function | Set | Clips | Version | Caught [95%] | False alarms [95%] |
|---|---|---|---|---|---|
| Violence, potential | Surveillance Camera Fight (CCTV) | 300 | before | 88.0% [83, 93] | 2.0% [0, 4] |
| Violence, potential | Surveillance Camera Fight (CCTV) | 300 | final | 86.0% [80, 91] | 2.0% [0, 4] |
| Violence, critical | Surveillance Camera Fight (CCTV) | 300 | before | 36.0% [29, 44] | 0.0% [0, 0] |
| Violence, critical | Surveillance Camera Fight (CCTV) | 300 | final | 60.0% [52, 68] | 0.0% [0, 0] |
| Falls | OOPS-Fall (home accidents, hand-held) | 818 | **video model (default since 27 Dec)** | 84.3% [82, 87] | 27.3% [17, 38] |
| Falls | OOPS-Fall (home accidents, hand-held) | 818 | earlier model (switch) | 64.2% [61, 68] | 24.7% [16, 34] |
| Falls | HARE (staged, 4 CCTV cameras) | 5739 | **video model (default since 27 Dec)** | 51.3% [48, 54] | 4.7% [4, 5] |
| Falls | HARE (staged, 4 CCTV cameras) | 5739 | earlier model (switch) | 57.9% [55, 61] | 21.4% [20, 23] |
| Zone entry | CAVIAR shopping centre (0.81 h) | 432 events | final (new) | 87.3% [84, 90] | 69 an hour |
| Loitering | CAVIAR shopping centre (0.81 h) | 74 events | final (new) | 81.1% [71, 88] | 40 an hour |
| Object left | CAVIAR bags (3.9 min) | 4 events | final (new) | 2 of 4 | 4 other alerts, both kinds |
| Object removed | CAVIAR bags (3.9 min) | 1 events | final (new) | 1 of 1 | 4 other alerts, both kinds |
| Suspicious | MNNIT staged theft, unseen shop (25 Dec) | 182 | before | 0.0% [0, 0] | 0.0% [0, 0] |
| Theft by body pose | PoseLift, real store (47 videos) | 4846 frames | tried, not used | 15.8% of theft frames | 5% by design; AUC 0.61 |

False alarms on normal footage, whole live app (MEVA; the same footage for both, so its second use for the video model):

**Video fall model (default since 27 Dec)**

10.81 hours, 132 files, 3 cameras.

| Alert | Count and rate [95%] |
|---|---|
| All | 2 alerts, 0.19 an hour [0.02, 0.67] |
| Critical level | 0 alerts, 0.0 an hour [0.0, 0.34] |
| Distress: fall | 0 alerts, 0.0 an hour [0.0, 0.34] |
| Distress: hands covering face | 1 alerts, 0.09 an hour [0.0, 0.52] |
| Violence: violence | 1 alerts, 0.09 an hour [0.0, 0.52] |

All windows were scored for falls. Only 23 of the 132 videos were replayed live, so the other kinds are a lower bound.

**Earlier fall model (switch)**

10.81 hours, 132 files, 3 cameras.

| Alert | Count and rate [95%] |
|---|---|
| All | 21 alerts, 1.94 an hour [1.2, 2.97] |
| Critical level | 20 alerts, 1.85 an hour [1.13, 2.86] |
| Distress: fall | 20 alerts, 1.85 an hour [1.13, 2.86] |
| Violence: violence | 1 alerts, 0.09 an hour [0.0, 0.52] |

## Stability (measured with the earlier fall model)
6.0 hours on 27 Dec, on mains power, with nothing heavy beside it (`outputs/mission/soak_6h.json`): ended cleanly. 12 faults
were injected (camera lost, frozen picture, crashed worker, nearly full storage; three of each) and all 12 recovered, in
9.2 s at most. Memory fell from 3.2 to 2.9 GB on average (peak 3.6 GB), so no leak shows. A decision takes 0.42 s
(median) after the window ends, the same at the start and at the end; the slowest took 1.3 s. No window was lost.
Every control and error message was also tried in the real app: 48 checks, 0 failed.

## What worked, and why
- **Training a whole video model** on fights. It learns movement, not only single pictures. Retraining without softened
  labels let it be more certain, so 60% of fight clips score above the top threshold instead of 36%.
- **Rules for things that need no learning**: a zone, a time limit, a missing object. They work in a new place without
  training, and the reason given is exactly what fired.
- **Fixing the plan before the test.** Models, thresholds and rules were committed with file hashes before any locked
  footage was scored (`PREREG_FINAL.md`), so the disappointing results can be believed as much as the good ones.

## What still fails, and when
- **Falls**: on CCTV 51% are caught, by day and by night. Getting down to the floor is taken for a fall in 12% of clips, getting
  up in 4%. Cameras looking straight down fool it, and so does a fight in the demo.
- **Poor pictures** (tried with the earlier fall model only): with noise, darkness and compression together, falls caught went from 19 to 10 of 20 development clips.
  Violence scores hardly moved, but few of those videos held a fight.
- **The earlier fall model** (a switch): 58% caught on CCTV, but 21% false alarms; it takes getting up for a fall in 41% of clips.
- **Zones and long stays** in a busy place: 69 and 40 false alerts an hour, before live mode joins repeated ones.
- **Left objects**: 2 of 4 bags. **Theft**: five attempts learned the shop, not the act.
- **Very short fights**: the live app alerts only after two windows in a row, about 2.5 s later. The violence figures judge
  each 2-second clip alone, so they do not show how many short fights live mode misses. A 5-second fight clip played
  once gave no live alert, although its score was 1.00.
- **Violence** in ordinary fast movement at home: one demo scene shows such a false alert on purpose.
- **A motionless scene** can be taken for a frozen picture for some seconds; those seconds are not scored.
- **The person named** in a violence alert is a guess that was never measured.

## Simulated only
Crouching is tested on computer-made clips only. The full left/removed logic test, and the bag in demo mode, are
computer-made too. Simulated results are never counted as accuracy.

## Faults found during the final test, all disclosed in FINAL_RESULTS.md
- Zone score: 15 of 52 videos were first left out by a set-up gap. The full set, which is lower, is the result.
- Bag score: the first scorer looked for the labels in the wrong field; corrected after the alerts were visible.
- Live against file check: silent notes were first counted as alerts. No test video had an alert, so that check is weak.
- File analysis crashed on `.mpg` videos; fixed, other results unchanged.

## Numbers to quote, and not to quote
See `docs/viva/NUMBERS.md`. Quote: violence 86% / 2%; falls 51% / 5% on CCTV. Do not quote:
96% as the present system, 66% / 28% as the main fall figure, or any simulated or demo figure as accuracy.

## What only you can do
See the top of `docs/build/HUMAN_TODO.md`. First: try your own camera, film your own falls.

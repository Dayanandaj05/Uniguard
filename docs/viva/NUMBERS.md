# Figures that are safe to quote, with the wording to use

| Topic | Say exactly this | Source |
|---|---|---|
| Violence (demo-new) | "96.0% accuracy, 96.5% of fights caught, 4.5% false alarms on the 400 RWF-2000 test clips, at the demo's threshold; one pre-registered run on a test set we had used before. 95.8% without clips that share content with training." | configs/demo_results_new.json; outputs/verify/VERIFY.md |
| Violence (paper 1 reproduction) | "Our reproduction of paper 1's design scores 75.2% on the same clips." | same |
| Falls | "In 5-second windows, as the system runs, 66% of falls are caught with 28% false alarms on CAUCAFall (100 clips), a set it was not trained on." | docs/build/fall_stage6.json |
| Suspicious | "About half of crime videos: 52% recall with 2.5% false alarms on 111 validation videos. It only says watch." | configs/demo_results_new.json |
| Scene model (review only) | "93.4% accuracy, 88.4% balanced accuracy, 78.7% recall, normal against anomalous, on a UCF-Crime test list that had been used before. Not used live." | configs/demo_results_new.json |
| Speed | "For one 720p camera with a few people, a decision 0.7 s after each 5-second window ends (95th percentile, 32 minutes, MacBook Air M4 on mains)." | docs/build/RESULTS.md |
| False alarms | "On 0.67 hours of normal surveillance footage: no violence or fall alarms, 3 posture alerts and 3 suspicious marks an hour. Too little footage to promise a rate." | docs/build/false_alarms_demo_new.json |
| Stability | "1.5 hours on battery with injected faults: no crash, every staged event caught, every fault recovered. Not yet tested overnight." | docs/build/soak_rehearsal.json |
| What it is | "A single-camera live prototype." | |

## Added 25 Dec: footage never used before (each set scored once, models and thresholds fixed)
| Topic | Say exactly this | Source |
|---|---|---|
| Violence | "On 300 CCTV clips from a source we had never used: 88% of fights caught, 2% false alarms, 93% accuracy." | outputs/experiments/2026-12-25_locked/violence.json |
| Falls (live model) | "On 818 videos of real accidents: 64% of falls flagged and 25% false alarms. They are handheld home videos, not a fixed camera." | .../falls_oops.json |
| Suspicious | "On 182 staged shoplifting clips from another shop it caught none. It does not carry over to a new place." | .../shop.json |
| Fall false alarms | "On 2 hours of footage from six cameras never used before: 1.5 false fall alarms an hour (footage not hand-checked)." | .../fall_alarms_meva.json |
| Stability | "1.5 hours on mains with injected faults: no crash, every staged event caught, every fault recovered. Not tested overnight." | outputs/experiments/2026-12-25_soak/soak.json |

The older rows above about false alarms on 0.67 h and stability on battery are replaced by these.

## Do not quote
- 60% / 6% for falls without saying "whole clips"; 96% for falls (a model not in use).
- 93.4% as the live suspicious figure.
- "Unseen" or "used once" for any TEST set of the older rows (the three sets of 25 Dec above are the exception). "State of the art". "Better than the published 94%".
- 99.2% (RLVS) as a comparison with paper 1's 97%. 0.991 (a validation figure) as a test figure.
- Staged events caught in the stability test as accuracy (several clips were training or validation data).

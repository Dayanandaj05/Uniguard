# UniGuard demo, 5 minutes

Written for demo-safe. For the version with the 96% violence model, DEMO_SCRIPT_NEW.md overrides the lines it names.

## Before you start
    cd ~/unigaurd && git checkout demo-safe && scripts/demo.sh
Run it once 10 minutes early. It verifies the weights, warms the models and opens the browser. Wi-Fi is not needed.
Plug in the charger and close other heavy apps. A 5 s clip takes about 5 s to analyse, the 20 s shop clip about 15 s.

## Talk track
| Time | Click | Say |
|---|---|---|
| 0:00 | How it works | "UniGuard joins three PSG papers in one pipeline: violence, distress and suspicious activity. One person tracker feeds all three, and one alert logic gives Normal, Potential or Critical." |
| 0:45 | Live analysis, clip 1, Analyse | "A fight in a cafe. The violence model scores a 5 second window. These clips are examples I chose for variety, not proof of accuracy." |
| 1:30 | Alert details | "Every alert has a time, a score, evidence and a heatmap. Who did it is a guess from movement, and the screen says so." |
| 2:00 | Live analysis, clip 2, Analyse, then Alert details | "A fall. A classifier reads the body keypoints over time." |
| 2:45 | Clip 3, Analyse | "Shoplifting footage. Each person is scored separately. It is only a hint: the model learnt from video-level labels." |
| 3:30 | Clip 5 (normal), then clip 6 | "A normal street scene raises nothing." Clip 6: demo-safe misses this fight; say so. demo-new catches it. "Alerts support a person; they do not replace one." |
| 4:15 | Results | "These are measured numbers, each with its dataset, clip count and protocol, beside what the papers report." |

## If something fails
- Analysis hangs or errors: press **Show recorded run** (a real run of the same clip, labelled as recorded).
- Browser closed: open http://127.0.0.1:8501.
- "port is in use": `PORT=8502 scripts/demo.sh`.
- Dashboard will not start: play demo/recording/walkthrough.webm, or show demo/recording/*.png and the MP4s in cache/demo_runs/*/annotated.mp4.

## Honest answers
**Why is violence about 75% when the paper says 97%?**
The paper's 97% is on RLVS. The demo number is on RWF-2000 (surveillance footage, official test folder), which is harder. The same design trained on RLVS scores 96% on our own RLVS split, close to the paper (splits differ, so not identical). On the same RWF test a larger video transformer (VideoMAE, in the Results table) scores 95%; it is a benchmark, not part of paper 1's design.

**What did you build yourself?**
The shared front-end wiring, window scoring, our own version of CATA attention from the abstract (no code was published), the fall classifier, the per-person suspicious model, the alert state machine, evidence clips with heatmaps, the dashboard and the evaluation with fixed rules. Pretrained and not mine: YOLOv8, DeepSORT, MobileNetV2 and VideoMAE weights.

**What is the novelty?**
Integration, not a new algorithm: three behaviour categories in one explainable pipeline on a laptop, with per-alert evidence and honestly measured errors. Do not claim state of the art.

**What are the limitations?**
Misses a third of fights at the live setting; 17% false alarms on RWF non-fights. Falls: 60% caught on the unseen CAUCAFall set, 6% false alarms there, about 21% on staged everyday actions. Suspicious activity: weak labels, about half of crime videos caught. Staged and public data, not this campus. Not real time on a laptop.

**What is improving now?**
A fine-tuned video transformer, used by demo-new: 96.0% on the RWF-2000 test (400 clips, one pre-registered read; that test set had been scored before). demo-safe does not use it.

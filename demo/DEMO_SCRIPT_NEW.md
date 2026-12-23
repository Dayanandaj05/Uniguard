# demo-new: the same demo with the overnight violence model

Start (stop any running dashboard first):

    cd ~/unigaurd && git checkout demo-new && UNIGUARD_DEMO=configs/demo_new.yaml scripts/demo.sh

Use DEMO_SCRIPT.md, with these differences.

- Violence model: a fine-tuned VideoMAE-Base video transformer, not paper 1's MobileNetV2 design.
- "Why is violence about 75%?": on the official RWF-2000 test (400 clips, one pre-registered read) this model scores 96.0%
  (95% CI 94.2-97.7). The previous CATA model scores 75.2% on the same clips. That test set had been scored before tonight.
- Do NOT call clip 6 a missed fight: this model raises Critical on it (0.95). Clips 1, 5 and 6 were in its training data,
  so they show how it behaves, not how accurate it is.
- No failure case is prepared for this model. Say it: about 4 in 100 test clips are wrong, in both directions.
- Heatmaps are gradient x activation on the transformer's patches, not Grad-CAM.
- Falls and suspicious activity are unchanged.

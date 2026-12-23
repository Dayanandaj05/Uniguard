# demo-new: the same demo with the overnight violence model

Start (stop any running dashboard first):

    cd ~/unigaurd && git checkout demo-new && UNIGUARD_DEMO=configs/demo_new.yaml scripts/demo.sh

Use DEMO_SCRIPT.md, with these differences.

- Violence model: a fine-tuned VideoMAE-Base video transformer, not paper 1's MobileNetV2 design.
- "Why is violence about 75%?": on the official RWF-2000 test (400 clips, one pre-registered read) this model scores 96.0%
  (95% CI 94.2-97.7). The previous CATA model scores 75.2% on the same clips. That test set had been scored before tonight.
- Do NOT call clip 6 a missed fight: this model raises Critical on it (0.95). Clips 1, 5 and 6 were in its training data,
  so they show how it behaves, not how accurate it is.
- Show one honest limitation on clip 1: in the crowd nobody is tracked long enough, so the alert says no one is singled
  out. The system detects the scene, it does not say who did it.
- About 4 in 100 test clips are wrong, in both directions.
- Clip 2: the red banner covers the whole 5-second window, so it appears before the person is down. Say: "it judges the
  window as a whole".
- Test sets are not fresh. RWF-2000 test had been read on 16, 18 and 20 Dec; an 18 Dec VideoMAE run already scored 95.3%.
- 96.0% is at the Potential threshold (0.49). At the Critical threshold (0.95) the same clips give recall 53% with 0.5%
  false alarms. Without the 15 test clips that share content with training clips it is 95.8%.
- "Do falls score 96%?" Not the model in this demo: its recall on unseen CAUCAFall is 60% with 6% false alarms.
- "Suspicious 93%?" Not in this demo: the per-person model here catches about half of crime videos.
- Heatmaps are gradient x activation on the transformer's patches, not Grad-CAM.
- Falls and suspicious activity are unchanged.

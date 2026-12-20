# UniGuard: slide outline (for the college template)

1. Title: UniGuard, an explainable pipeline for violence, distress and suspicious activity in surveillance video. Name, guide, PSG Tech.
2. Problem: too much footage to watch; three PSG papers each cover one behaviour (violence, distress, suspicious activity).
3. Aim and scope: one pipeline, alerts for a human to review, recorded video, prototype (not real time).
4. Architecture diagram: video -> YOLOv8-pose + DeepSORT (shared) -> 5 s windows -> three modules -> alert state machine -> evidence + dashboard + Telegram.
5. Violence module (paper 1): MobileNetV2 + BiLSTM + motion-aware temporal attention (CATA), our reading of the abstract.
6. Distress module (paper 2): posture rules on 17 keypoints + fall classifier; emotion and gender left out (why).
7. Suspicious module (paper 3): per-person CNN-LSTM + Grad-CAM.
8. Alerts and explanations: Normal / Potential / Critical, false-alarm budgets (10% standard, 5% strict), evidence clip, person image, heatmap, attention; faithfulness test.
9. Evaluation protocol: validation carved from train by source group; test read only with frozen models (twice); rules committed before results.
10. Results, violence (docs/RESULTS.md tables "first test access" and "second test access"): CATA vs baseline vs CLIP ensemble vs VideoMAE benchmark.
11. Results, cross-dataset (RLVS) and real footage (MEVA false alarms per hour).
12. Results, falls (staged clips, leave one subject out; yolov8n vs yolov8m) and the deployed pipeline on the RWF test.
13. What did not work, and why (domain shift; arbitration cost; retraining) - shows the rules were kept.
14. Demo: dashboard screenshots (analyse, alert with evidence, run details, review queue).
15. Limitations and future work.
16. Thank you / questions.

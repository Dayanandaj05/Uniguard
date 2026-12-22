# Pre-registration: UCF-Crime test (written before the read, 23 Dec 2026)
One read of the authors' anomaly test list, chosen classes (196 videos after removing the duplicate Normal 937).

- Task: normal vs suspicious, one score per video.
- Model: top-3 multiple-instance pooling over 32 segments, features VideoMAE-Base (Kinetics) + CLIP ViT-B/16 (`both_topk`);
  mean logit of the 15 fold models (5 folds x 3 seeds). Code: scripts/overnight/ucf_mil.py.
- Threshold -0.218901 on the logit: best balanced accuracy on out-of-fold training scores (0.9314, AUC 0.979, n = 550).
- Lead metrics: balanced accuracy and recall (always answering "anomalous" or "normal" scores 0.50 balanced).
- Folds are stratified by class over videos (the known duplicate videos were removed first).
- Reported whatever the result; no second attempt.
- Earlier reads of this test list: e4_person_crime and e4_person_live_threshold (17 Dec); e3_ucf.

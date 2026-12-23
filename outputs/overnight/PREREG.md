# Pre-registration: RWF-2000 violence test (written by scripts/overnight/driver.py before the read)
Written 2026-12-23 05:17 IST. Exactly one read of the official RWF-2000 `val` folder (400 clips) follows.

- PRIMARY: one model trained on all 1600 official-train clips for 8 epochs (8-epoch cosine schedule).
- SECONDARY: mean probability of the 5 cross-validation fold models at the same epoch.
- Model: MCG-NJU/videomae-base-finetuned-kinetics, all layers fine-tuned, head `mean`, person-union crop: False.
- Preprocessing: 16 uniform frames of 32 cached frames, whole frame resized to 224x224, ImageNet normalisation; flip
  averaging: False.
- Threshold 0.489998: best accuracy on the out-of-fold scores (OOF accuracy 0.9450, AUC 0.9750).
- Reported whatever the result; no second attempt.
- Earlier reads of this test set (audit): 16 Dec BiLSTM heads, 16 Dec pretrained VideoMAE, 18 Dec frozen system (which
  included a VideoMAE-Base fine-tuned on our train split: AUC 0.990, accuracy 0.953), 20 Dec CATA + CLIP ensemble.

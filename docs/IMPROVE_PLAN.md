# UniGuard improvement plan (branch `improve`, started 19 Dec 2026)

Rules: test set never read for any choice; every number from a script with a `data_source`; one final test access
at the end, with Daya's OK. Experiments write to `outputs/experiments/<date>_<name>/`. Machine limits: M4 Air, disk
96% full (8 GB free), so heavy jobs go to Kaggle.

## Ranked list (expected gain is a hypothesis, not a measurement)

| # | Improvement | Expected gain | Effort | Risk |
|---|-------------|---------------|--------|------|
| 1 | **Stronger frozen backbones (DINOv2, CLIP) under the own BiLSTM/CATA head.** The live CATA reaches 0.912 val AUC; frozen MobileNetV2 features reach 0.85. Modern self-supervised features may close part of the gap to VideoMAE-FT (0.99) while staying our own small head. | Val AUC +0.03 to +0.08 if the hypothesis holds | Low: one Kaggle extraction (about 20 min), training is seconds | Low (validation only; a deviation from paper 1 to state) |
| 2 | **Better pose model** (YOLOv8s/m-pose or YOLO11-pose instead of v8n) for the fall classifier and posture rules. Fall recall at the 5% budget is only 0.38. | Fall recall at fixed false alarms +5 to +15 points | Low to medium | Speed falls 2 to 3x; keypoint-feature distribution shifts, so the classifier is retrained |
| 3 | **Track identity continuity** (ByteTrack / BoT-SORT with re-ID, or longer memory). The fall clip shows ID 1 before the fall and ID 11 after. | Fewer ID switches; alerts name the same person as the video | Medium | Medium: changes every track-based feature |
| 4 | **Cross-category arbitration.** On staged falls, 4 of 6 clips also raised Violence or Suspicious Potential alerts. | Fewer wrong-category alerts at equal recall | Low | Low (must show violence recall unchanged on RWF val) |
| 5 | **Fall domain shift**: add hard normal-activity negatives from unlabeled surveillance-like footage to the sequence model, which beat the forest on staged data but failed on MEVA. | Fall false alarms down on real footage | Medium to high | Medium: the evaluation footage must stay separate from training |
| 6 | **Suspicious activity** (paper 3): person-level supervision from UCF-Crime temporal annotations. Recall is 0.41 to 0.52. | Unknown | High | Medium |
| 7 | **Speed / stream mode**: 4 to 8 fps now. Frame skipping, smaller input, a live camera or RTSP source in the dashboard. | Usable live demo | Medium | Low |
| 8 | **Engineering**: CI (pytest on push), refreshed lock file, README refresh. | Reliability | Low | Low |

## E5: frozen DINOv2 / CLIP features under the own head (item 1)

- Hypothesis: the temporal head is not the bottleneck; MobileNetV2's ImageNet features are. DINOv2 / CLIP features
  with the same BiLSTM (attn, cata) raise validation AUC.
- Data: official-train clips only (our train 1,344 + validation 256). Test clips are never opened by the extraction
  script (it refuses any path outside `train/`), and `test.npz` is not read.
- Backbones: `facebook/dinov2-small`, `facebook/dinov2-base` (Apache-2.0), `openai/clip-vit-base-patch16` (MIT).
  Same 16 frames at 224x224 as the live pipeline.
- Baselines (from their own result files): frozen MobileNetV2 attn 0.8503, cata 0.8484 mean val AUC over seeds 0,1,2;
  live CATA (end-to-end fine-tuned) 0.9116 val AUC.
- **Rule, fixed before any result:** mean validation AUC over seeds 0,1,2 (best of attn / cata).
  `>= 0.932` and no seed below 0.912 means ADOPTABLE as a candidate scorer. `0.90 to 0.932` means PROMISING: next
  step is partial fine-tuning of the backbone on Kaggle. Below 0.90 the backbone is rejected. An adoptable candidate
  still has to pass a false-alarm and cross-dataset check (RLVS test is not the RWF test set) before it replaces
  CATA, and the swap is stated as a deviation from paper 1.
- Script chain: `scripts/extract_backbone_features.py` (Kaggle) then `scripts/train_violence_backbones.py` (Mac).
  Output: `outputs/experiments/<date>_e5_backbones/summary.json`.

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

## E6: cross-category arbitration (item 4)

- Problem: at the standard setting, Violence alerts appear on 22 of 76 staged-fall tuning clips (and on 8 of 85 normal
  ones), mostly after the fall, when a second person gathers round the fallen one; Suspicious alerts on 6 of 76.
- Disclosure: the rules below were designed after viewing the baseline alerts of the tuning clips, so the benefit side
  is in-sample (the rules have no fitted parameter except the 5 s span, which is one window). The cost side
  (violence recall) needs data the rules did not see: our RWF validation clips.
- Variants (`src/fusion/arbitration.py`, off by default): `F` fall precedence (drop Potential Violence / Suspicious
  alerts that involve a person with a Critical fall alert within 5 s, unless the violence score reaches Critical),
  `G` two-person gate (drop Potential Violence when fewer than two people were tracked in the window), `FG` both.
- **Rule, fixed before results**, at the standard preset, all four required: (1) clips with a Distress alert on the
  fall clips unchanged; (2) Violence + Suspicious alerts on the fall clips fall by at least 30%; (3) RWF validation
  fight clips with a Violence alert fall by at most 2 clips (needs the `rwfval` cache: otherwise the cost is
  unmeasured and NOTHING is adopted); (4) alerts on normal clips (tuning, MEVA, RWF non-fight) never increase.
  Several variants passing: the one with fewer rules.
- Data steps: Kaggle `pack_rwf_val_clips.py` (our 256 validation clips, from the official train folder, never the
  test folder), unzip to `cache/rwf_val_clips`, then `python scripts/alarm_signals.py rwfval` (about 35 min on the M4),
  then `python scripts/e6_arbitration.py`. The 256 clips stay on the Mac for the later pose-model and tracker experiments.

## E7: larger pose model for the fall classifier (item 2)

- Hypothesis: yolov8n-pose's keypoints are the limit (low recall at 5% false alarms); a larger pose model gives cleaner
  keypoints and so better fall features. Same tracker, same classifier, same 230 clips (UR Fall + GMDCSA24, leave one
  subject out); candidates yolov8s-pose, then yolo11s-pose and yolov8m-pose if time allows (AGPL-3.0, like the live model).
- Metric: pooled out-of-fold recall at 5% false alarms on the normal clips, plus AUC; tracking speed measured while tracking.
- **Rule, fixed before any candidate result:** replace yolov8n-pose only if recall at 5% false alarms rises by at
  least 8 points, AUC does not fall, and tracking runs at 6 frames/s or more on the M4 (the live model does 13 to 14).
  A passing model must still be checked on MEVA false alarms and retrain the live classifier before going live.
- CAUCAFall (used three times already) stays untouched. With 76 falls the recall estimate is coarse (one clip is 1.3
  points); the verdict reports it as measured and says so.

## E8: tracker identity through a fall (item 3)

- Observation before the experiment (existing caches, no new run): single-actor fall clips keep one track in only
  17 to 33% of clips (2.5 to 2.7 tracks on average); normal clips keep one in 44 to 55%, and their longest track covers all
  detected frames. A lying person's box shape and look differ from the standing one, so DeepSORT's IoU and appearance
  gates end the track. The fall classifier reads one track at a time, so splitting may hide falls.
- Hypothesis: a longer track memory and looser gates keep one identity through the fall and raise fall recall.
- Method: cache detections and appearance features once (live detector yolov8n-pose); replay DeepSORT settings
  (max_age 30 to 150, max_iou_distance 0.7 to 0.95, max_cosine_distance 0.2 to 0.5) on identical detections.
- **Rule, fixed before results:** a setting replaces the live one if (1) mean tracks per fall clip falls by at least
  25%, (2) mean tracks per normal clip does not rise by more than 5%, (3) pooled leave-one-subject-out recall at 5% false
  alarms does not fall, (4) AUC does not fall. A passing setting must still be checked on MEVA (more than one person
  at once, where merging two people into one track is the risk) before going live.

## E9: CLIP-CATA as a violence scorer (follow-up to E5)

- E5 result: frozen CLIP ViT-B/16 features under our own CATA head reach 0.935 mean validation AUC (seeds 0 to 2),
  above the live fine-tuned CATA (0.912) by more than the E5 bar. E5 only compared models on validation AUC; a scorer
  also has to hold its false-alarm rate where alerts are decided.
- Build: three heads (seeds 0, 1, 2; trained on our train split, epoch chosen on our validation split) averaged
  as one scorer, saved to `weights/cata_clip.pt`; runtime in `src/models/clip_cata.py`; optional pipeline mode, off by
  default. Frozen CLIP backbone instead of paper 1's fine-tuned MobileNetV2 is a stated deviation. No spatial
  Grad-CAM (a ViT has no conv feature map); the frame attention is kept.
- Method: thresholds by the live procedure (`budget_sweep.py`): the Potential threshold admits at most the budget
  of normal distress tuning clips (two-window persistence rule). Recall is then read on our RWF validation clips and
  MEVA false alarms are replayed with the real alert code, both against the live CATA at the same budgets.
- **Rule, fixed before the tuning / MEVA scores exist:** at the standard (10%) budget the CLIP-CATA scorer is
  offered as an OPTIONAL mode if (1) ensemble validation AUC is at least 0.932, (2) RWF-validation fight recall is at least
  5 points above the live CATA's at the same budget, (3) MEVA Violence alerts are no more than the live scorer's
  count plus one (8 clips, so a few alerts decide it). Making it the DEFAULT additionally needs a cross-dataset
  false-alarm and recall check on RLVS (needs Kaggle) and Daya's decision.

## E10: yolov8m-pose for the fall module (follow-through of E7, and E8's tracker setting on top)

- E7 result: yolov8m-pose passed its rule (recall at 5% false alarms 0.459 vs 0.376, AUC 0.903, 20.9 fps). That rule
  required two more things before it could go live: a retrained fall classifier and a MEVA false-alarm check. The
  fall gate that killed the sequence model in the audit was exactly MEVA, so it is the gate here too.
- Candidate: yolov8m-pose, a fall forest retrained on its keypoints (230 clips), thresholds from leave-one-subject-out
  scores at the 10% (standard) and 5% (strict) budgets. Second candidate: the same plus E8's best DeepSORT setting
  (`age90_iou_cos`, chosen on yolov8n detections, so out of sample for this detector).
- MEVA: the 8 normal videos (0.67 h) are re-tracked with yolov8m-pose under both tracker settings in one pass.
- **Rule, fixed before any of these results:**
  (B) MEVA fall alerts at the standard threshold are at most the live system's count on the same footage plus 1;
  (C) leave-one-subject-out recall at the 10% budget is at least the live classifier's (0.523).
  Passing both makes yolov8m an OPTIONAL "accurate falls" mode (`--weights weights/yolov8m-pose.pt --fall-model ...`), off by
  default: switching the detector changes every module (speed about 2x slower, the person and violence modules were
  tuned on yolov8n boxes), so making it the default is Daya's decision.
  The tracker setting is offered only if, on top of yolov8m, recall at 5% rises by at least 3 more points, AUC does not
  fall, and the same MEVA gate (B) holds under that setting.

## E11: fair retry of CLIP-based violence scoring (follow-up to E9's failed gate)

- E9 set the budget threshold on the small staged distress clips, where CLIP scores sit far below RWF scores, so its recall was
  not interpretable. Here the threshold is set on one common footing: 10% of our RWF-validation NON-FIGHT clips, for every scorer
  (live CATA, CLIP-CATA, mean-logit ensemble of the two). Recall is then read on the RWF-validation fights at that
  same budget (in-sample for all three, so the comparison between them is equal-footing; absolute values are optimistic).
- Alerts: MEVA (8 normal videos) and the 85 normal tuning clips are replayed through the real alert code with each scorer's
  threshold; the live scorer keeps its live standard threshold (0.691) for the alert-count baseline.
- **Rule, fixed before any E11 number exists:** a CLIP-based scorer (CLIP alone or the ensemble, whichever has the higher
  RWF-val AUC) is offered as an optional mode only if (1) its recall at the common 10% budget is at least 5 points above live
  CATA's, (2) its MEVA Violence alerts are at most 1 (live standard: 0, plus 1), and (3) at most 15% of normal tuning
  clips get a Violence alert. Otherwise the CLIP route is closed. Default-on would still need an RLVS check and Daya's decision.

## E12: RLVS cross-dataset check of the CATA + CLIP-CATA ensemble (for default-on)

- CATA scores of the RLVS validation (rlvs_val.csv) and test (rlvs_test.csv) clips exist (Kaggle jobs confirm-scores, confirm-scores-val);
  CLIP-CATA scores are computed from CLIP embeddings extracted on Kaggle (`scripts/clip_feats_rlvs.py`) with the saved E9 heads.
  Neither model trained on RLVS.
- Threshold: the highest of the 10% budget thresholds of the ensemble's scores on RWF-validation normals and RLVS-validation normals
  (the method of `violence_default_threshold.py`); read once on RLVS test.
- **Rule, fixed before any RLVS CLIP score exists:** the ensemble may be switched on by default (Daya's decision still needed) only if on
  RLVS test at that threshold the false-alarm rate is at most 12% AND recall is at least 10 points above CATA's at its live standard
  threshold (0.691). Otherwise it stays optional. The same read on RWF validation is reported.

## E13: SECOND TEST ACCESS, CATA + CLIP-CATA ensemble on the RWF-2000 test (approved by Daya, 20 Dec)

- Model and thresholds frozen before any test number: the E11 ensemble (live CATA + the 3 E9 CLIP-CATA heads, mean of logits),
  thresholds from `configs/clip_ensemble_thresholds.json` (standard 0.865, strict 0.967; from RWF-validation normals). CATA test
  scores are the per-clip scores of the first final test (`cache/kaggle_runs/final-rwf-test/out/system_rwf_test.csv`); only the
  CLIP embeddings of the 400 test clips are new (`scripts/clip_feats_rwf_test.py`).
- Reported, nothing decided: AUC (95% bootstrap CI) of CATA, CLIP-CATA, ensemble; at the strict and standard thresholds the
  ensemble's accuracy, precision, recall, false-alarm rate, next to CATA at its own strict (0.959) and standard (0.691) thresholds.
  No threshold, model or setting is changed after this read; it is logged in outputs/results/test_access_log.csv as the second test access.

## E14: partial fine-tuning of the ViT backbone under our CATA head (Kaggle GPU)

- Hypothesis: training the last 2 blocks of CLIP ViT-B/16 (plus its final norm and projection) with the head, as paper 1 fine-tunes
  the last MobileNetV2 blocks, lifts validation AUC above frozen CLIP-CATA (0.936 mean over 3 seeds). DINOv2-base (frozen 0.909)
  is run the same way as a second candidate. 8 epochs, epoch picked on our validation split (as for every other model); seeds 0, 1, 2.
- **Rule, fixed before any E14 number:** a fine-tuned backbone becomes the candidate to replace the frozen CLIP-CATA heads (in the
  optional ensemble mode) only if its mean validation AUC over the 3 seeds is at least 0.950 and no seed is below 0.936. The
  replacement would then have to repeat the E11 gates (recall at the common 10% budget, MEVA alerts, normal tuning clips) before
  it is used. Test set not read.

## E15: follow-through for the fine-tuned DINOv2-base (E14 passed: mean val AUC 0.966, seeds 0.966 / 0.962 / 0.969)

- Scorer: the three E14 DINOv2-base heads (last 2 blocks fine-tuned), probabilities averaged; alone ("dino") and averaged in
  logit space with live CATA ("dino_ensemble"), the same construction as E11.
- Gates (E11's, fixed before any E15 number): thresholds at 10% of our RWF-validation non-fights for every scorer; then for the
  candidate with the higher RWF-val AUC: (1) recall at that budget at least 5 points above live CATA's, (2) MEVA Violence alerts at
  most 1, (3) at most 15% of normal tuning clips with a Violence alert.
- **Replacement rule:** the DINOv2 candidate replaces the CLIP ensemble as the `--violence-model ensemble` scorer only if it passes
  (1) to (3) AND its recall at the common 10% budget on RWF val is at least 3 points above the CLIP ensemble's (0.828) AND an RLVS
  check (Kaggle, threshold = higher of RWF-val and RLVS-val 10% thresholds, read once on RLVS test) gives false alarms at most 12%
  and recall not below the CLIP ensemble's 0.867. Otherwise the CLIP ensemble stays. The RWF test set is not read (CLAUDE.md:
  no further test reads), so the report would carry validation and RLVS numbers for it, not a test number.

## E15b: the same follow-through for the fine-tuned CLIP ViT-B/16 (E14 passed: mean val AUC 0.968, seeds 0.962 / 0.971 / 0.970)

- Identical gates and replacement rule to E15 (common 10% RWF-val budget; recall +5 over live CATA; MEVA alerts at most 1; normal
  tuning clips at most 15%; replaces the CLIP ensemble only if recall at the budget is at least 3 points above 0.828 AND an RLVS
  check gives false alarms at most 12% and recall not below 0.867). Fixed before any E15b number. If both E15 and E15b qualify,
  the one with the higher RLVS recall at its threshold is used. The RLVS step needs Kaggle (pending while offline).

## E16: unified evaluation of the whole pipeline (evaluation only; changes nothing)

- Question: when every module runs together, does the right module alert on each kind of clip, and how often does a wrong
  module fire? Until now each module was tested on its own data, and the whole system only on RWF fights and MEVA normals.
- Data (held-out or validation only; the RWF test set is NOT read): our RWF validation split (145 fights, 111 non-fights);
  GMDCSA24 held-out subjects 1 and 4 (33 falls, 36 normal daily activity; used before for evaluation, never for tuning);
  MEVA normal school footage (0.67 h) by replaying cached tracks and scores through the real alert code. UCF-Crime test videos
  are not on the Mac; a Kaggle run of the full pipeline on them is a follow-up (E16b).
- Systems: default (CATA) at standard and strict; `--violence-model vit` (fine-tuned CLIP) at standard. Each clip goes through
  `scripts/run_pipeline.py` exactly as a user would run it; only `alerts.json` and `run_log.json` are kept.
- Reported per true category (fight, fall, normal): share of clips with an alert from the correct module (recall), with an
  alert from a wrong module (cross-category alerts), with no alert, and for normal clips the share with any alert (false
  alarms); plus MEVA alerts per hour by module. Clip-level, Potential or Critical counts as an alert. No adoption decision
  rests on E16; the RWF validation clips were used to pick thresholds, so their rates are optimistic (stated in the report).

## E17: who is involved in a fight? Violence-person attribution against hand labels

- Labels: Daya marks, for 40 (at least 30) fight clips from OUR validation split with 2+ tracked people (seed 42; tool
  `scripts/attribution_labels.py`, `src/app/label_attribution.py`), every track ID that takes part in the fight. Clips marked
  "can't tell" are dropped. Labels: `labels/attribution_rwfval.csv`. The test set is not used.
- Candidates (fixed now, before any label exists), each naming at most 2 IDs over the whole 5 s clip:
  A. live: tracks held for a third of the window, ranked by Grad-CAM heat inside the box x (0.01 + limb movement).
  B. motion: every track seen in at least 8 frames, ranked by mean normalised limb speed (the same movement measure as A).
  C. motion + contact: B's score x (1 + 1 / (1 + d)), where d is the smallest centre distance (in mean body heights) to
     another candidate over the clip, so moving people close to another person rank higher.
- Measures over labelled clips: hit@1 = the first named ID is involved; bystander rate = share of clips where any named ID is
  not involved; named precision = involved named IDs / named IDs.
- **Rule:** B or C replaces A only if its hit@1 is at least 15 points above A's AND its bystander rate is not higher than A's.
  If both qualify, the higher hit@1 wins; tie -> B (simpler). Otherwise A stays, with the "near the action, not verified"
  wording. Disclosure: the idea for B/C came from one demo clip (restaurant fight, from our validation split) where A named a
  seated bystander; that clip may be among the 40.

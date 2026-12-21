# UniGuard: what we built, from the beginning (notes for Daya)

Written 21 Dec 2026. Every number below comes from a result file named next to it; the full metric tables are in
`notebooks/UniGuard_quantitative_analysis.ipynb` (rebuild with `python scripts/build_analysis_notebook.py`).
Day-by-day status: `STATUS.md`. Pre-declared experiment rules: `docs/IMPROVE_PLAN.md`.

---

## 1. The project in one paragraph
UniGuard joins three PSG Tech papers into one system that watches recorded surveillance video and raises alerts for three
kinds of abnormal behaviour: **violence** (paper 1: a MobileNetV2-LSTM with context-aware temporal attention, "CATA"),
**distress** (paper 2: body-posture rules such as a fall, plus face emotion and Telegram alerts) and **suspicious activity**
(paper 3: YOLOv8 + DeepSORT tracking, a per-person CNN-LSTM, and Grad-CAM explanations). One shared front-end tracks every
person; each module scores 5-second windows; an alert state machine turns scores into Normal / Potential / Critical alerts;
each alert comes with evidence (tagged clip, person image, heatmap) that a human reviews. Alerts ask a person to look; they
do not accuse anyone.

## 2. How the system works, step by step
1. **Cut the video into windows**: 5 s long, a new one every 2.5 s, 16 frames each at 224x224 (`src/features/windows.py`).
2. **Track people** with YOLOv8n-pose (boxes + 17 body keypoints) and DeepSORT (keeps an ID per person across frames)
   (`src/frontend/tracks.py`).
3. **Score each window** with three modules:
   - Violence: CATA (`weights/cata_rwf.pt`): MobileNetV2 turns each frame into features, a BiLSTM reads the 16 frames in
     order, temporal attention weighs the frames, and a motion-energy signal (how much the picture changes) is added.
     Output: probability of a fight.
   - Distress: posture rules on the keypoints (lying down for 3 s, hands over face 2 s, raising hands 1 s) and a fall
     classifier (random forest on pose features such as body angle and how fast the hips drop) (`src/person/`).
   - Suspicious activity: each tracked person's crops go through a CNN-LSTM trained on UCF-Crime; output: probability that
     this person behaves suspiciously, and the closest crime class (`src/experts/suspicious.py`).
4. **Decide alerts** (`src/fusion/alerts.py`): a score above the Potential threshold for 2 windows in a row raises Potential;
   above the Critical threshold raises Critical; hysteresis and a 30 s cooldown stop repeats. Thresholds come from a
   **false-alarm budget**: the threshold that flags at most 10% (standard) or 5% (strict) of normal clips.
5. **Explain** (`src/actions/evidence.py`, `src/xai/`): annotated video; per alert a 5 s clip that tags the person and says
   why; the person's image; a Grad-CAM heatmap (violence) or the joints that triggered (posture).
6. **Notify and review**: Telegram message (dry run unless a bot token is set); the dashboard's review tab stores
   confirmed / false-alarm verdicts in `outputs/app/reviews.csv`.

Run it: `python scripts/run_pipeline.py VIDEO --out DIR [--preset strict]`, or the dashboard
`streamlit run src/app/dashboard.py`.

## 3. Data, and the rule that protects the results
| Dataset | Used for |
|---|---|
| RWF-2000 (2,000 surveillance clips, fight / no fight) | violence training, validation and the main test |
| RLVS (2,000 clips, violence / not) | second dataset: checks that violence models work on data they never saw |
| UR Fall, GMDCSA24, CAUCAFall, Le2i | falls and daily activity (public, staged) for distress |
| UTD-MHAD, KTH | crouch / arm-motion rules |
| UCF-Crime (subset) | suspicious activity (Assault, Burglary, Fighting, Robbery, Shoplifting vs normal) |
| MEVA (school cameras) | real normal footage: counts false alarms per hour |
| FER-2013 | face-emotion model |

**The test-set rule.** RWF-2000's official `val` folder (400 clips) is our **test set**. Our *validation* set (256 clips)
was carved from the train folder by source video, so clips from the same original video never sit on both sides (no leak).
Every threshold, epoch and model choice was made on validation. The test set was read only twice, both logged in
`outputs/results/test_access_log.csv`: the frozen system (18 Dec) and the CATA + CLIP ensemble (20 Dec, E13, approved).
A near-duplicate check found 9 of 400 test clips (2.25%) with a near copy in train: no material leak
(`outputs/results/rwf_duplicate_check.json`).

**The experiment rule.** From 17 Dec every experiment wrote its adoption rule into a commit *before* its results existed;
a change that missed its rule was not adopted even if it looked better. This is why several "better-looking" ideas are
reported as not adopted.

## 4. Timeline: what we did and what we learned

### 15-16 Dec: setup and the first violence models
- Mac M4 for local work, Kaggle notebooks for heavy jobs (Colab was dropped: GPU quota, lost files).
- Cached frozen MobileNetV2 features for all RWF clips; trained three BiLSTM heads (mean pooling, attention, CATA-style),
  3 seeds each. Validation AUC about 0.85; test AUC about 0.82-0.83, accuracy about 0.74-0.75; the three variants are
  statistically tied (McNemar p 0.23-0.71) (`outputs/results/e1_test_summary.json`). Far below the paper's ~94%.
- Pretrained VideoMAE (a video transformer someone else fine-tuned on RWF) as a reference: test AUC 0.886
  (`e2_videomae_summary.json`); its training data is undocumented, so it stayed a reference only.

### 16-17 Dec: the full pipeline
- Built the shared tracker, pose rules (thresholds tuned on tuning clips only, then frozen and run once on held-out
  subjects: fall F1 0.75, `pose_rules_heldout.json`), alert state machine, Telegram, annotated video.
- Distress clips: 230 public staged clips (UR Fall, GMDCSA24) instead of filming our own; test = GMDCSA24 subjects 1 and 4.
- Fall classifier beat the hand-written fall rule on CAUCAFall, a dataset never used for tuning: F1 0.81 vs 0.77
  (`fall_heldout_cauca.json`). Adopted.
- Fine-tuned VideoMAE on our train split: validation AUC 0.991. Trained the paper-3 person model on UCF-Crime and an emotion
  CNN on FER-2013 (test accuracy 0.67; but no signal on our distress clips, AUC 0.43, so emotion is not used in alerts).

### 17 Dec: realignment to the three papers
- Daya realigned the project: violence must be **paper 1's CATA**, not VideoMAE. Trained the paper-1 family end to end
  (MobileNetV2 fine-tuned, not frozen): validation AUC baseline 0.861, fine-tuned 0.871, **CATA 0.912**
  (`cache/kaggle_runs/cata-rwf/out/cata_rwf.json`). Trained on RLVS, CATA reaches 95.7% test accuracy (paper reports 97%).
- Too many false alarms (72% of normal tuning clips alerted). Fixed with a rule set beforehand: each module may fire on at
  most 5% of normal clips. MEVA false alarms dropped from 43 to 3 per hour; the cost was recall (`alarm_tuning.json`).

### 18 Dec: the final test, and finishing touches
- **Final RWF test, once** (`outputs/results/final_rwf_test.json`): CATA AUC 0.873 (validation 0.912); at the strict alert
  threshold, precision 0.895, recall 0.555, false alarms 6.5%. Whole system, any alert: accuracy 0.755, recall 0.69,
  false alarms 18%. Fine-tuned VideoMAE: AUC 0.990, accuracy 0.953, far above CATA.
- Switched the live setting to the 10% budget ("standard") after the test, chosen on validation; 5% stays as "strict".
- Completion: VideoMAE as a second opinion on CATA alerts (not adopted: lost too much recall on RLVS); posture cues measured
  alone; speed work (tracking 2 -> 13-14 fps); dashboard with evidence and review queue; gender inference left out on
  ethical and accuracy grounds.

### 19 Dec: improvement branch (`improve`), experiments E5-E11, audit and UI pass
Daya granted broad autonomy for improvements, keeping the test-set and rule-before-results discipline.
- **E5**: frozen CLIP ViT-B/16 features under our CATA head: validation AUC 0.935 (vs live CATA 0.912). Promising.
- **E6** two-person gate for violence (stop a lone falling person reading as a fight): cost too many real fights. Not adopted.
- **E7/E10** bigger pose model (yolov8m): fall recall at 5% false alarms 0.459 vs 0.376; passed, offered as the optional
  `--accurate-falls` mode (narrow pass, about 9 of 109 falls).
- **E8** tracker settings: more recall, but missed the rule's own criterion. Not adopted.
- **E9** CLIP-CATA alone: too many alerts on MEVA. Not adopted. **E11** CATA + CLIP ensemble with thresholds set fairly on
  RWF validation: passed, became an optional mode.
- Audit: fall sequence model, suspicious persistence, person x scene fusion, VideoMAE ensemble: each measured, none adopted
  as default (reasons in STATUS.md). UI and logging checked in a real browser; 152 tests.

### 20 Dec: second test, fine-tuned backbones, the accurate mode
- **E12** CLIP ensemble on RLVS: recall 0.867 at 4% false alarms vs CATA 0.840 at 15.3%; stays optional by its rule.
- **E13 second test read** (approved): ensemble AUC 0.918 vs CATA 0.873; better on both recall and false alarms at both
  settings (`outputs/experiments/2026-12-20_e13_second_test/summary.json`).
- **E14** fine-tuned the last 2 blocks of CLIP and DINOv2 under the CATA head (the way paper 1 fine-tunes MobileNetV2's last
  blocks): validation AUC 0.968 (CLIP) and 0.966 (DINOv2).
- **E15 / E15b** checked them on every gate (recall at the 10% budget, MEVA alerts, normal clips, then RLVS). Fine-tuned
  CLIP won: on RLVS, never seen, recall 0.967 at 6% false alarms vs CATA 0.840 at 15.3%
  (`outputs/experiments/2026-12-20_e15b_clip_ft/rlvs.json`). It is now the optional accurate mode
  (`--violence-model vit`). **CATA stays the default**, because it is the paper-1 reproduction.
- Speed benchmark of all modes; UI consistency fixes; a 3-minute demo video (`outputs/showcase/demo/uniguard_demo.mp4`).

### 21 Dec: what the demo revealed
- In a crowded, low-resolution fight the system named a seated bystander as the "possible suspect". Cause: the tracker loses
  the moving fighters (they get short, broken IDs), so only steady, visible people are candidates; Grad-CAM does not
  localise fighters in crowds. The *alert* was right; the *person* was wrong. Next steps: honest wording ("people near the
  action, not verified"), a labelled set to measure attribution, and a motion-based ranking tested against it.
- Gap found: no single test runs all three categories through the current pipeline. Next experiment: a unified evaluation.

## 5. The models and where they stand
| Module | Model | Status | Key held-out result |
|---|---|---|---|
| Violence | P1 CATA (MobileNetV2-BiLSTM + attention + motion) | **live default** | RWF test AUC 0.873; RLVS recall 0.84 at 15% FA |
| Violence | Fine-tuned CLIP ViT-B/16 + CATA head | optional accurate mode | RLVS recall 0.967 at 6% FA; val AUC 0.972 |
| Violence | CATA + frozen CLIP ensemble | optional (superseded) | RWF test AUC 0.918 |
| Violence | Fine-tuned VideoMAE | benchmark, optional `--high-accuracy` | RWF test AUC 0.990 |
| Distress | Fall classifier (random forest) | live | CAUCAFall F1 0.81 (original threshold) |
| Distress | Posture rules | live (crouch off) | lying down P 0.74, R 0.42 |
| Distress | yolov8m fall mode | optional `--accurate-falls` | recall at 5% FA 0.459 vs 0.376 |
| Distress | Emotion CNN | trained, not used | FER-2013 accuracy 0.67 |
| Suspicious | Per-person CNN-LSTM | live | UCF test AUC 0.829; 6-class macro F1 0.30 |

## 6. What the metrics mean (for the viva)
- **Accuracy**: share of clips classified correctly. Misleading when classes are unbalanced.
- **Precision**: of the alerts raised, how many were real. **Recall**: of the real events, how many were caught.
- **F1**: harmonic mean of precision and recall (high only if both are high).
- **Specificity**: share of normal clips left alone. **False-alarm rate** = 1 - specificity.
- **AUC**: chance that a random event clip scores higher than a random normal clip; threshold-free (0.5 = coin, 1 = perfect).
- **False-alarm budget**: we pick the threshold so that at most 10% (or 5%) of normal validation clips would alert. In
  surveillance, false alarms make operators ignore the system, so we accept missed events for fewer false alarms.
- **Why validation is optimistic**: thresholds and the best epoch were chosen on it. Test and cross-dataset numbers are the
  honest ones.

## 7. Honest limitations (say these before an examiner does)
1. Our CATA reproduction (RWF test AUC 0.87, accuracy about 0.75) is well below paper 1's reported ~94%; we had only the
   abstract, so CATA is our own reading of it.
2. The accurate CLIP mode has no RWF test number (test reads used up); its evidence is validation and RLVS.
3. Distress data are staged public clips, not real incidents; hands-over-face and raising-hands cannot be evaluated.
4. Suspicious activity separates suspicious from normal moderately, but naming the crime is unreliable (few test videos).
5. Cross-category alerts: scene models sometimes fire on staged falls; the suspicious module fires on many fights.
6. Person attribution for violence is a heuristic with no ground truth yet, and fails in crowds (see 21 Dec).
7. Not real time on a laptop (about 8 fps end to end on 720p); thresholds are not calibrated per camera.

## 8. Likely viva questions, short answers
- *Why is your accuracy lower than the paper's?* Different data split discipline (grouped split, untouched test), only the
  abstract was available, and we report test not validation. On RLVS, trained there, CATA reaches 95.7%, close to the paper.
- *Why not use the best model (VideoMAE / fine-tuned CLIP) by default?* The project reproduces paper 1; the better models are
  offered as measured, optional improvements with their costs stated.
- *How do you know you didn't overfit to the test set?* Grouped splits, thresholds from validation only, two logged test
  reads, rules committed before results, and a near-duplicate check.
- *How is this explainable?* Attention over frames, Grad-CAM heatmaps, the triggering joints, and a plain-text reason per
  alert; a deletion test shows the highlighted frames matter (logit drop 1.03 vs 0.05 for random frames,
  `outputs/results/faithfulness.json`).
- *What happens with a false alarm?* The operator marks it in the review tab; verdicts are saved to measure real false-alarm
  rates later.

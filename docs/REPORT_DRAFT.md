# UniGuard: report draft (content for the college template)

Draft text for the project report and slides. Numbers are not repeated here: each claim points to a table in
`docs/RESULTS.md` (generated from the JSON outputs by `scripts/make_results_summary.py`) or to the named JSON file.
Rerun that script before copying numbers into the template.

## 1. Problem and aim
Surveillance footage is too long for people to watch. Three PSG College of Technology papers each address one kind of
abnormal behaviour: violence (paper 1, context-aware temporal attention over MobileNetV2 + BiLSTM), distress (paper 2,
face emotion and pose rules with alerts) and suspicious activity (paper 3, YOLOv8 + DeepSORT + CNN-LSTM with Grad-CAM).
UniGuard joins them into one pipeline that tracks people once, runs the three modules on every 5-second window, and raises
explainable alerts for a person to review. It is a prototype for recorded video, not a real-time product.

## 2. System
- Front end: YOLOv8n-pose finds people and 17 body keypoints; DeepSORT keeps track identities. Shared by all modules.
- Windows: 5 s, stride 2.5 s, 16 uniformly sampled frames at 224x224.
- Violence (paper 1): CATA, our implementation of the abstract (only the abstract was available): MobileNetV2 with the last
  five blocks fine-tuned, a BiLSTM, and temporal attention whose scores also see inter-frame motion energy.
- Distress (paper 2): posture rules on keypoints (lying for 3 s, hands over face, raising hands) and a learned fall
  classifier (random forest on per-track pose features). Face emotion was trained (FER-2013) but did not separate falls
  from normal activity, so it is left out of alerts; gender inference is left out for ethical and accuracy reasons.
- Suspicious activity (paper 3): a per-person CNN-LSTM on tracked person crops (UCF-Crime), with Grad-CAM.
- Alerts: Normal / Potential / Critical state machine (two consecutive windows, hysteresis, 30 s cooldown, deduplication).
  Thresholds follow a false-alarm budget: each module may fire on at most 10% (standard) or 5% (strict) of normal clips.
- Explanations: annotated video, per-alert evidence clip, image of the person, Grad-CAM heatmap, attention over frames.
  A deletion test shows the explanations are faithful (`outputs/results/faithfulness.json`).
- Interface: Streamlit dashboard (analyse, review queue, pipeline description); Telegram notification (dry run by default).

## 3. Method and evaluation protocol
- RWF-2000: the official "val" folder is our test set (400 clips). Our validation split (256 clips) is carved from the
  official train folder by source group, so no source video is in both. Every threshold and model choice is made on
  validation (or leave-one-subject-out on the fall clips). The test set was read twice in total: once for the frozen
  system (18 Dec) and once for the CLIP ensemble (E13, 20 Dec), both with models and thresholds fixed beforehand.
- Every improvement experiment wrote its adoption rule into the repository before its results existed (`docs/IMPROVE_PLAN.md`,
  E5 to E14). Results that miss a rule are reported as not adopted, even when they look better.
- Other data: RLVS (cross-dataset violence, never trained on by the CLIP models), UR Fall and GMDCSA24 (staged falls),
  CAUCAFall (held-out falls), UCF-Crime (suspicious activity), MEVA (0.67 h of normal campus footage for false alarms).

## 4. Results (tables in docs/RESULTS.md)
- Violence on the RWF-2000 test (table "first test access"): CATA reaches AUC 0.87, above the frozen-backbone baseline,
  but far below the roughly 94% accuracy published for RWF-2000 models and below a fine-tuned VideoMAE (AUC 0.99), which we
  keep as an accuracy benchmark. Our CATA is a reproduction from an abstract, trained on 1,344 clips.
- Improving the violence score without leaving paper 1's design: frozen CLIP ViT-B/16 features under our CATA head
  raise validation AUC from 0.91 to 0.94 (table "backbones"); averaging that model with CATA gives the CLIP ensemble.
  On RLVS, which neither model saw, the ensemble finds more fights with about a quarter of CATA's false alarms (table "RLVS").
  Second test access (E13, models and thresholds frozen beforehand): on the RWF-2000 test the ensemble's AUC is 0.92
  against CATA's 0.87, and at both alert settings it finds more fights with fewer false alarms (table "second test access").
  It stays an optional mode: its pre-declared rule for becoming the default asked for a larger recall gain on RLVS.
- Going one step further (E14, E15b): fine-tuning the last two blocks of the CLIP backbone under the same CATA head, the way
  paper 1 fine-tunes MobileNetV2's last blocks, raises validation AUC to about 0.97. On RLVS it finds far more fights than CATA
  at well under half of CATA's false-alarm rate (table "RLVS"), and raises no alerts on MEVA. It is the accurate optional mode;
  it has no RWF test number because the test set was not read again.
- Falls (table "Falls"): a larger pose model (yolov8m) finds more falls at the same false-alarm rate on staged clips and
  raises no fall alerts on MEVA; offered as an optional "accurate falls" mode because it is about twice as slow.
- Deployed pipeline on the RWF test (table "Deployed pipeline"): the violence alert is precise but misses many fights at
  the strict setting; the suspicious-activity module also fires on many fights (expected, they are suspicious); the distress
  module almost never fires on fights (correct: fights are not falls).
- False alarms on real footage: MEVA, a few alerts per hour at the standard setting (`outputs/results/false_alarms_current.json`).

## 5. What did not work (all with their rules in docs/IMPROVE_PLAN.md and STATUS.md)
- Retraining CATA with stronger augmentation, extra datasets, distillation from VideoMAE, ensembles of CATA seeds.
- A sequence model for falls: better on staged datasets, worse on real footage (domain shift).
- Cross-category arbitration (a fall suppresses a violence alert; a two-person gate for violence): cost too many fights.
- Looser tracker settings, two-window persistence for the suspicious module, person + scene score fusion.
- Thresholds set on staged clips do not transfer to other cameras (E9): budgets must be set on footage like the target.

## 6. Limitations
- Not real time: about 7 to 9 fps end to end on 720p on a MacBook Air M4 (more with the optional modes).
- Distress data are public staged datasets, not real incidents; posture rules for hands over face / raising hands could not
  be evaluated (no labelled clips).
- Suspicious-activity categories (6 UCF classes) are unreliable (macro F1 about 0.3); the module is used as "something
  suspicious", not to name the crime.
- Track identities can change after a fall; alerts name the likely later ID, a heuristic.
- RWF-2000 provenance: the Kaggle copy was used; the official release needs an author agreement.
- The CLIP and VideoMAE options are deviations from paper 1, reported separately from the paper-1 reproduction.

## 7. Future work
- Calibrate thresholds per camera from its own normal footage (`scripts/calibrate_site.py`).
- Collect real (non-staged) distress footage with consent; evaluate the posture rules.
- A streaming runner with a GPU for real-time use.

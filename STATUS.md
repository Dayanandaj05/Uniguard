# UniGuard status
Updated: 2026-12-18 (final test done). Keep this short: newest results first; move finished items to DONE.

NEXT: report and slides (college template needed). Optional: more fall data.

AUDIT PASS 19 Dec (plan: weak modules, robustness, violence accuracy; rules in commits before results)
- Fall, forest + 1D-CNN on pose sequences (`fall_sequence_model.json`, `fall_sequence_cauca.json`, `fall_sequence_replay.json`): passed both accuracy steps (pooled leave-group-out recall at 5%: forest 0.29, CNN 0.44, average 0.46; CAUCAFall AUC 0.963 vs 0.906, recall 0.26 vs 0.20; CAUCAFall now used three times) but FAILED the go-live gate: on MEVA normal footage it raised 7 fall alerts in 0.67 h against 1 for the live forest (and 14% vs 5% of normal tuning clips). Staged datasets improve, real surveillance footage gets worse (domain shift). NOT live; model saved in `cache/fall/fall_classifier_seq.joblib`, code in `src/person/fall_sequence.py` (`analyse` accepts it). Possible next step: unlabeled MEVA-like negatives for training, but then MEVA can no longer be the test.
- Suspicious, two consecutive windows instead of one (`suspicious_persistence.json`, rule in commit before results): NOT adopted. At the 10% normal-clip budget the threshold falls 0.965 -> 0.940 but UCF val recall falls 0.52 -> 0.25 (false alarms 2.5% -> 0%, MEVA alerts 2 -> 1). Caveat: UCF person clips are 8 sampled positions per video, not consecutive 2.5 s windows, so this test is only a rough match; the single-window row reproduces the live numbers exactly. Not tried: fusing with the scene score, UCF frame-level labels.
- Violence ensemble (CATA + fine-tuned VideoMAE, mean of logits; `violence_ensemble.json`, `violence_site_calibration.json`): with a threshold taken from RWF validation it does NOT transfer (RLVS false alarms 25% vs CATA 10%; rule failed, default stays CATA). With the threshold set on the site's own normal clips (RLVS test halves, 100 splits, 10% budget) recall is CATA 0.80, VideoMAE 0.98, ensemble 0.95 at false alarms about 11% for all. Built as an OPTIONAL mode, off by default: `python scripts/run_pipeline.py VIDEO --out DIR --high-accuracy` (defaults in `configs/violence_ensemble.json`, per-camera thresholds from `python scripts/calibrate_site.py FOLDER_OF_NORMAL_CLIPS`, needs 10 or more clips). Slower: VideoMAE runs on every window. The final-test, dashboard and live default are unchanged. The rule for offering it was written after seeing the uncalibrated result (disclosed in the script).
- High-accuracy default threshold (`violence_default_threshold.json`, rule in commit before the RLVS-validation scores): default = highest 10% threshold of RWF-val and RLVS-val normals (0.705). Read once on RLVS test: ensemble recall 0.927 at 7.3% false alarms (RWF val: 0.931 at 3.6%) vs CATA at its live threshold 0.840 at 15.3%. False alarms pass (<=12%), recall gain 8.7 points misses the 10-point bar, so it STAYS OPTIONAL by the rule, although it is better on both axes here. Switching it on by default is Daya's call (config `enabled` + defaults would use these thresholds).
- Suspicious, person x scene score fusion (`person_scene_fusion.json`, rule in commit before the scores arrived): NOT adopted. UCF val (111 videos, 71 anomalous), recall at 10% false alarms on its normals: person 0.75 (AUC 0.858), scene CATA 0.68 (0.849), logistic fusion 0.72 (0.846, 5-fold repeated 20x). Fusion is no better than the person score alone. Scene scores are per 32-segment video approximations; the person model stays as is.
- Violence: the live CATA is already fine-tuned end to end (MobileNetV2 backbone trained, `train_cata.py` CONFIGS), so the "frozen backbone" explanation of the gap to VideoMAE does not hold; 11 retrainings and the distillation did not close it. Reported as is: CATA = paper-1 reproduction, VideoMAE-FT = accuracy benchmark.
- Audit: 143 tests pass; no secrets found in git history, `.env` ignored; CLAUDE.md stale 17 Dec line fixed.

OVERNIGHT 18 Dec (run-at-full-speed pass)
- Fall classifier with Le2i (190 clips, 4 scenes; `fall_more_data.json`, rule fixed in commit before results): NOT adopted. Mean recall (Le2i leave-scene-out pooled, CAUCAFall) at the 5% setting 10.8% -> 20.6%, a gain of 9.8 points against the 10 needed; CAUCAFall AUC 0.906 -> 0.923; false alarms 0% on both. Live classifier unchanged. Le2i leave-scene-out AUC is lower for B (0.70 vs 0.76), so the gain is thin. CAUCAFall used a second time (no tuning).
- Speed: tracking 2 fps -> 13-14 fps (DeepSORT appearance network on MPS, batched; tracks and keypoints identical on 4 clips); CATA, Grad-CAM and person model on MPS (scores equal to 1e-6); seeking instead of decoding. End to end 7.5 to 8.7 fps on 720p clips (`benchmark_pipeline.py`).
- CATA distilled from fine-tuned VideoMAE (2 seeds, `cata_distill.json`): NOT adopted. Mean RWF val AUC 0.896 (needed 0.932; live CATA 0.912, teacher 0.991); RLVS test AUC 0.982 and recall 0.893 at 5% UCF false alarms pass, but RLVS clips were in its training (teacher only), so those two checks are not independent. Live CATA unchanged; RWF test not touched.

COMPLETION PASS 18 Dec (plan: finish end to end; report and slides excluded; rules written in commits before results)
- VideoMAE as a confirmation of CATA alerts: NOT adopted by the pre-declared rule (`violence_confirm.json`, `configs/violence_confirm.json` enabled=false). Combined rule on RWF val / RLVS test: false alarms 14.4% -> 0% and 15.3% -> 2.0%, F1 0.833 -> 0.854 and 0.843 -> 0.862, but RLVS recall 84.0% -> 77.3% (loss 6.7 points, limit 5). VideoMAE AUC on RLVS, which it never saw: 0.988 (CATA 0.921). Switch on by setting enabled=true; the decision is Daya's.
- Posture cues alone on held-out clips (`posture_cues.json`): lying down (3 s) P 0.74 R 0.42 F1 0.54 against fall clips as a proxy, false alarms 2.8%; crouching (off live; at 1 s) P 0.12 R 0.27; hands over face and raising hands cannot be evaluated (no clip contains them), false alarms 0.5% and 0.9% on ordinary activity.
- Pipeline: unreadable video gives a plain error (CLI and dashboard); 6 synthetic edge cases run clean. Dashboard has a strict/standard switch and a "Pipeline and models" tab. `scripts/verify_install.py`, `requirements-lock.txt`, `configs/alert_presets.json`.
- RWF near-duplicate check (`rwf_duplicate_check.json`, rule fixed beforehand: cosine >= 0.95 and median dHash distance <= 8, more than 5% of test clips flagged = leak): 9 of 400 test clips (2.25%, all NonFight, several exact copies) have a near-duplicate in train; train-vs-train baseline across groups 1.9%. Verdict: no material leak. On the 391 clean clips (`rwf_clean_subset.json`) AUC is VideoMAE 0.990 -> 0.990, CATA 0.873 -> 0.868, fine-tuned 0.874 -> 0.868, baseline 0.830 -> 0.823. VideoMAE's lead is real (it also scores 0.988 AUC on RLVS, never seen).

FINAL RWF-2000 TEST, run once 18 Dec on 400 official-val clips (`outputs/results/final_rwf_test.json`, commit 70cba30, thresholds at the 5% setting)
- Deployed alerts (5% setting): violence acc 0.745, P 0.895, R 0.555, false alarms 6.5%. Suspicious: R 0.475, false alarms 13.5%. Distress: R 0.01 (expected; fights are not distress), false alarms 2.5%. Any alert: acc 0.755, P 0.793, R 0.690, false alarms 18%.
- Paper-1 variants at 0.5 (AUC / acc): baseline 0.830 / 0.750, fine-tuned 0.874 / 0.755, CATA 0.873 / 0.755 (val AUC was 0.912, so it fell 0.04). CATA at the deployed threshold 0.959: R 0.555, false alarms 6.5%.
- Fine-tuned VideoMAE at 0.306: AUC 0.990, acc 0.953, P 0.941, R 0.965, false alarms 6%. Far above CATA. Same as its val AUC (0.991), and the near-duplicate check found no material leak (see COMPLETION PASS). VideoMAE was scored on this test once before fine-tuning. Stays a benchmark; CATA decides alerts (paper 1 reproduction).
- 10% budget switched on after this test (same day): fall 0.796, violence Potential 0.691, suspicious 0.965 (`alarm_budget_sweep.json`, `alarm_replay_budget.json`). The 10% setting was chosen on validation and tuning clips and is NOT covered by the final test above. MEVA 3 alerts in 0.67 h (4.5 per hour). The 5% values stay in `alarm_budget_sweep.json` as the strict setting.

OVERNIGHT 17-18 Dec (nothing below changed the live models; rules were set before results, `outputs/results/`)
- Violence retraining, 11 models (`cache/kaggle_runs/cata2-{a,b}`): not adopted. RWF val AUC means: current 0.912; stronger augmentation 0.899; + RLVS 0.867; + RLVS + UCF normals 0.873. RLVS test AUC 0.92 (RWF only) vs 0.999 (RLVS mixed in). One pre-declared 3-model ensemble: AUC 0.906, not adopted (`cata_ensemble.json`).
- Fall: motion features raise recall at 5% false alarms from 38% to 44%; under the 10-point bar, not adopted (`fall_model_compare.json`).
- Suspicious: normal-vs-suspicious model won cross-validation (63% vs 54%) but at the live budget gave 27% vs 41% val recall; not adopted (`person_model_compare.json`, `person_binary.json`).
- Explanations of CATA pass a deletion test on 120 validation fight clips (`faithfulness.json`): logit drop 1.03 vs 0.05 (top-3 attention frames vs random), 2.17 vs 0.91 (top-20% Grad-CAM area vs random rectangle).
- Speed on M4 with all modules: about 4 to 5 fps on 720p (`speed.json`); not real time.
- Dashboard shows each alert's evidence right after analysis; README rewritten.

REALIGNED 2026-12-17 (Daya): the project unifies the three papers; fall detection is only one posture of paper 2.
- Plan: shared YOLOv8 + DeepSORT; violence = paper 1 CATA (VideoMAE becomes a benchmark); distress = paper 2 postures (emotion left out for now); suspicious activity = paper 3 per-person CNN-LSTM with Grad-CAM. Gender detection: only later, if feasible.
- Done: posture alerts (lying, crouching, hands over face, raising hands; not yet evaluated), tagged evidence clip + person image + heatmap (`src/actions/evidence.py`).
- Paper-1 on RWF validation (256 clips, one seed, epoch picked on val; `cache/kaggle_runs/cata-rwf/out/cata_rwf.json`): AUC baseline 0.861, fine-tuned 0.871, CATA 0.912. CATA (`weights/cata_rwf.pt`) now decides violence alerts; VideoMAE is out of the live path.
- Paper-1 on RLVS (own 70/15/15 split by file, 300 test clips scored once; `cache/kaggle_runs/cata-rlvs2/out/cata_rlvs.json`): test accuracy baseline 0.950, fine-tuned 0.977, CATA 0.957 (AUC 0.997 to 0.999). Paper reports 97%. Variants not clearly separated. `weights/cata_rlvs.pt` kept; the live pipeline uses the RWF weights.
- Paper-3 per-person CNN-LSTM trained (`e4_person_crime.json`): video-level suspicious AUC val 0.862, test 0.829; 6-class macro F1 0.30 (category naming unreliable). Live threshold 0.840 set on val for "any person" use (`e4_person_live_threshold.json`): test recall 0.66, false alarms 8% of normal videos. All three modules are on in the pipeline.
- False alarms cut (17 Dec) by a rule fixed beforehand: each module fires on at most 5% of normal tuning clips (`alarm_tuning.json`). Fall threshold 0.841, violence Potential 0.959, suspicious 0.976; postures: lying 3 s, hands over face 2 s, raising hands 1 s, crouching off.
  - Replayed alerts (`alarm_replay_before.json`, `alarm_replay_after.json`): normal tuning clips with an alert 72% -> 12% (tuned on these, so optimistic); fall clips 100% -> 72%; MEVA (not tuned on, not hand-checked) 29 -> 2 alerts in 0.67 h (43 -> 3 per hour).
  - Cost: fall classifier recall 91% -> 38% (leave-one-subject-out); violence recall 88% -> 70% (RWF val); suspicious recall 68% -> 41% (UCF val).
  - Held-out fall results reported earlier used the old fall threshold. `weights/person_crime.pt` holds its threshold and is not in git: copy it (pack_private) before using another machine.
- Violence Grad-CAM does not localise the fighters in crowds; the pipeline names nobody when no one is tracked for a third of the window.
- CATA Critical threshold 0.994 from validation; Potential now set by the false-alarm rule above (`configs/cata_thresholds.json`).
- Hold the final RWF test until the realigned system is frozen (scripts/final_rwf_test.py still tests the old one).

DONE
- Split: 1,344 train (689 NonFight / 655 Fight), 256 val (111 / 145), 400 test (200 / 200). Group = filename minus final `_<digits>`. Group overlap train/val, train/test, val/test = 0.
- 9 BiLSTM runs, mean validation AUC: attn 0.8503, cata 0.8484, mean 0.8448 (seed std 0.003 to 0.007).
- Flip augmentation tested: val AUC mean 0.8401, attn 0.8510, cata 0.8525. Not adopted (gain under 0.01).
- Frozen test run (once), seed-mean AUC: mean 0.825, attn 0.822, cata 0.827. Ensemble AUC 95% CI about [0.77, 0.88] for all three.
- Accuracy at the max-F1 threshold is about 0.74 to 0.75; McNemar p 0.23 to 0.71. Variants are tied. Far below the published ~94% on RWF-2000.
- Attention vs motion correlation is near 0 (-0.24 to +0.03); deleting top-3 attended frames drops the score by 0.027 to 0.062 vs 0.003 to 0.009 for random frames.
- Balanced-accuracy threshold did worse on test (recall 0.57 to 0.64, accuracy 0.70 to 0.72).
- HF model cards reviewed; only the lmazzon70 VideoMAE is usable.
- VideoMAE full run, 256 val + 400 test, 0 failures (`outputs/results/e2_videomae_summary.json`): val AUC 0.934, test AUC 0.886 (95% CI 0.841 to 0.927). Validation threshold 0.985 (max-F1 and max balanced accuracy give the same one): val accuracy 0.902; test accuracy 0.800 (CI 0.751 to 0.853), recall 0.845, precision 0.775.
- Gate 1: passes (val AUC above 0.70; val minus test = 0.048, just under the 0.05 leak limit). Training data is undocumented, so it stays a reference baseline.
- Distress clips: public staged datasets replace own filming (a deviation; report as public data). 230 clips in `cache/distress/clips/` (manifest.csv): tuning 161 (76 fall, 85 normal), test 69 (33 fall, 36 normal). Sources: UR Fall (CC BY-NC-SA 4.0), GMDCSA24 (MIT / CC BY 4.0). Test = GMDCSA24 subjects 1 and 4.
- Public repo: github.com/Dayanandaj05/Uniguard (`main` = local branch `overnight`). Not pushed: RWF video, train/test npz, test predictions, videos, weights, CONTEXT.md. Move those with `python scripts/pack_private.py` (see WINDOWS_SETUP.md).
- Code written, tested on synthetic data only: front-end, runtime scorer, video-to-alerts pipeline, annotated MP4, fall-rule tuning script.
- Kaggle runner works (`scripts/kaggle_train.py`). Rerun of attn seed 0: val AUC 0.8506 vs saved 0.8483, accuracy 0.750 vs 0.770 (`cache/kaggle_runs/verify-attn/`). The saved run stays the reference.
- MobileNetV2 and VideoMAE cached on the Mac; `transformers` installed. Feature-match check on 8 validation clips: max score difference 0.0034 (`outputs/results/feature_parity.json`).
- Pipeline runs end to end on real video (`outputs/demos/`).
- Pose thresholds frozen, then run once on held-out subjects (`outputs/results/pose_rules_heldout.json`): fall P 0.62 R 0.94 F1 0.75; crouch (UTD) P/R 0.64; arm motion fires on all KTH clips (too low resolution), UTD P 0.48 R 0.92.
- Fusion adopted by the pre-declared rule (grouped CV 0.833 vs max rule 0.815), but on held-out falls it scores AUC 0.70 vs max rule 0.87 and fall rule 0.85 (`system_heldout_falls.json`). VideoMAE 0.42 there.
- Single-window videos now alert on one window (before, violence could never alert on a 5 s clip).
- Speed on M4: about 2 to 5 fps with people tracked; not real time.
- False alarms on MEVA (0.67 h, 15% of windows with a person): full system 3 alerts (4.5/h), fall only 2, violence only 4 (`false_alarms.json`; footage not hand-checked).
- Category fusion (violence on log-odds, max with fall): violence AUC 0.92, falls 0.81 on tuning (`category_fusion_cv.json`). Replaces the old fusion.
- Fall classifier beat the rule on new held-out CAUCAFall (`fall_heldout_cauca.json`): F1 0.81 vs 0.77, precision 0.85 vs 0.67, recall 0.78 vs 0.90. Adopted by the pre-set rule. On MEVA it raised 3 alerts against the rule's 2 (`false_alarms_current.json`).
- Grad-CAM (`outputs/gradcam/`), local showcase page (`python scripts/build_showcase.py` -> `outputs/showcase/index.html`).
- Fine-tuned VideoMAE on our train split (Kaggle `finetune-vmae`): val AUC 0.991, acc 0.96 at 0.5 (epoch picked on val). Weights `weights/videomae_finetuned.pt` (also in that notebook's output). Beat fusion (0.978), so system = max(fine-tuned VideoMAE, fall). Alert thresholds 0.30 / 0.80.
- MEVA false alarms rose to 5 in 0.67 h (violence 2: groups hurrying on stairs / through a door), `false_alarms_current.json`.
- Interface with evidence clips and review queue done; README rewritten. Second smoke run of the final test passed.
- UCF-Crime (`e3_ucf.json`): anomaly vs normal AUC 0.91, 6-class macro F1 0.33; test has only 3 Assault, 5 Fighting, 5 Robbery. RWF model on Fighting vs Normal AUC 0.99 (5 positives). Test list used once.
- Emotion cue (`emotion_fer2013.json`, `emotion_cue.json`): FER test accuracy 0.67; on distress tuning AUC 0.43. Not used in alerts.
OPEN
- Telegram: token stays in `.env`. Posture rules not evaluated on their own. Gender detection only if wanted later.

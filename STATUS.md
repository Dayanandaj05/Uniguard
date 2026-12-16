# UniGuard status
Updated: 2026-12-16. Keep this short: newest results first; move finished items to DONE.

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
IN PROGRESS
- Kaggle `meva` (false alarms). Then `scripts/false_alarms.py score` and finish `outputs/report/REPORT_DRAFT.md`.
FOR DAYA TO DECIDE
- Keep fusion, or switch the demo to the max rule? Switching now is a choice made after seeing held-out results, so say so in the report if you do. (Delete or rename `cache/fusion/fusion_model.joblib` to get the max rule.)
- Run the final RWF comparison once: `python scripts/kaggle_job.py --user dayanandaj --name final-rwf-test --datasets vulamnguyen/rwf2000 -- scripts/final_rwf_test.py --confirm_frozen`
DECISIONS made unsupervised
- UTD-MHAD used although its page states no terms of use (approved by Daya). KTH: non-commercial. MEVA: CC BY 4.0.
- Crouch gained a hip-to-ankle height cue (tuning data only). Only the fall rule raises alerts.
- Hands over face stays not evaluated: no public dataset found.
NEXT (priority order)
1. Front-end: `run_frontend.py` and tracks file.
2. Pose rules and window pose features.
3. Runtime scorer, plus a check that its features match the cached ones on validation clips only.
4. Distress clips split by person/source; Telegram bot; UCF normal test zip for false-alarm rate.
5. Fusion + alert state machine, then E2, E4, E5, E8 and failure analysis.
6. Report, claim audit, demo recording. TODO: confirm scope (lite T1 or full T1) once hours and deadline are known.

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
IN PROGRESS
- VideoMAE scoring on Kaggle: first run scored 0 clips because `ROOT` was still a placeholder. Fix with the glob, smoke test (`scored 8, failed 0`), then the full run.
- Distress clips (40 to 60, own filming with consent) and a licence-only web source list: not collected yet.
NEXT (priority order)
1. Finish VideoMAE and apply the rules in section 9 (Gate 1).
2. Front-end: `run_frontend.py` and tracks file.
3. Pose rules and window pose features.
4. Runtime scorer, plus a check that its features match the cached ones on validation clips only.
5. Distress clips split by person/source; Telegram bot; UCF normal test zip for false-alarm rate.
6. Fusion + alert state machine, then E2, E4, E5, E8 and failure analysis.
7. Report, claim audit, demo recording. TODO: confirm scope (lite T1 or full T1) once hours and deadline are known.

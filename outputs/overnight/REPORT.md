# UniGuard overnight report, 23 Dec 2026

## 1. Which demo to show
**`demo-new` if you have 10 minutes to run through it first; otherwise `demo-safe`.** Both passed the same start-up
check and headless-browser walkthrough (no page errors). You have not seen demo-new yet.

    cd ~/unigaurd && git checkout demo-new && UNIGUARD_DEMO=configs/demo_new.yaml scripts/demo.sh   # 96% violence model
    cd ~/unigaurd && git checkout demo-safe && scripts/demo.sh                                      # yesterday's models

Check by hand, one clip at a time:

| clip | demo-safe | demo-new |
|---|---|---|
| 1 cafe fight | Violence | Violence Critical |
| 2 coffee room | Distress (fall) | Distress (fall) |
| 3 shop | Suspicious | Suspicious Potential |
| 4 home, 5 street | nothing | nothing |
| 6 "missed fight" | nothing | **Violence Critical** (do not call it a missed fight) |

Also open the Results tab. Talk track: demo/DEMO_SCRIPT.md, plus demo/DEMO_SCRIPT_NEW.md for demo-new.
Clips 1, 5 and 6 are from RWF-2000's train folder, so demo-new was trained on them; they are examples, not evidence.

## 2. Old and new, per category

| category | model, protocol | n | accuracy (95% CI) | bal. acc | recall | precision | F1 | AUC | false alarms | TN FP FN TP | majority | 90%? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Violence | OLD CATA, RWF-2000 test, thr 0.691 | 400 | 0.752 (not stored) | 0.752 | 0.675 | 0.799 | 0.732 | 0.873 | 0.170 | - | 0.50 | no |
| Violence | **NEW VideoMAE, RWF-2000 test, pre-registered** | 400 | **0.960 (0.942-0.977)** | 0.960 | 0.965 | 0.955 | 0.960 | 0.985 | 0.045 | 191 9 7 193 | 0.50 | **yes** |
| Violence | NEW 5-fold ensemble (secondary), same read | 400 | 0.960 (0.943-0.977) | 0.960 | 0.970 | 0.951 | 0.960 | 0.991 | 0.050 | 190 10 6 194 | 0.50 | yes |
| Violence | NEW out-of-fold, RWF train | 1600 | 0.945 (0.933-0.957) | 0.945 | 0.955 | 0.936 | 0.946 | 0.975 | 0.065 | 748 52 36 764 | 0.50 | yes |
| Violence | NEW RLVS 5-fold CV (not the demo weights) | 2000 | 0.992 (0.987-0.995) | 0.992 | 0.994 | 0.989 | 0.992 | 0.997 | 0.011 | 989 11 6 994 | 0.50 | yes |
| Falls | see the table below | 100 | 0.96 leave-one-subject-out; 0.72 cross-dataset | | | | | | | | 0.50 | yes / **no** |
| Suspicious | NEW scene MIL, UCF test, pre-registered | 196 | 0.934 | **0.884** (0.82-0.94) | **0.787** | 0.925 | 0.851 | 0.959 | 0.020 | 146 3 10 37 | 0.760 | **no** on bal. acc |

Intervals are bootstraps over source groups (violence) or subjects (falls); the UCF interval is of balanced accuracy,
bootstrapped over videos. Sources: outputs/overnight/{violence,falls,ucf_test,ucf_cv}.json.

## 3. Against the three papers

| paper | their number | ours | like for like? |
|---|---|---|---|
| P1 CATA MobileNetV2-LSTM, RLVS | 97% | 99.2% (RLVS 5-fold CV, VideoMAE); 95.7% (CATA, our 70/15/15 split) | **No.** P1's split is unknown, and VideoMAE is a different model |
| P2 distress: pose 74.29%, overall 78.33% | evaluation set not named | falls 96% / 72% on CAUCAFall | **No.** Different data and task (falls only) |
| P3 suspicious, selected UCF-Crime, 89.2% | test protocol not stated | 93.4% accuracy, 88.4% balanced (normal vs anomalous) | **No.** Their classes and protocol are unknown; ours is two-class |

## 4. Chart
outputs/overnight/accuracy_by_category_overnight.png (scripts/overnight/plot_report.py). The older chart is untouched.

## 5. Why violence improved
The old model reads 16 frames separately with a small ImageNet image network and joins them afterwards. VideoMAE is a
video transformer that was pretrained on 400 action classes (Kinetics) and looks at space and time together; we then
fine-tuned all of it on RWF's 1600 training clips.

| screening on 256 validation clips (best epoch, optimistic; used only to choose) | accuracy |
|---|---|
| old CATA, same clips (AUC 0.912) | 0.836 |
| VideoMAE-Base, CATA head | 0.977 |
| VideoMAE-Base, mean pooling (**chosen**: within 1 point, simpler, smaller) | 0.980 |
| VideoMAE-Large, CATA / mean | 0.984 / 0.988 |
| chosen + crop to people | 0.984 (under the 1-point bar, not used) |

The gain comes from the video backbone. The CATA attention head added nothing on top of it here (0.977 vs 0.980).
A VideoMAE-Base fine-tune on 18 Dec already scored 0.953 on this test, so 0.960 is **not** a meaningful gain over that;
what is new is a pre-registered run with cross-validation, and the model working in the demo.

Thresholds of demo-new (rule committed first): Potential 0.490, Critical 0.946. MEVA normal footage: 1 of 955 windows
at Potential, none at Critical, no two in a row. About 0.6 s per 5 s window on the CPU, plus about 2 s for a heatmap.

## Falls (finished; source outputs/overnight/falls.json)
Evaluation set CAUCAFall, 100 clips, 10 subjects, majority baseline 0.50. Intervals are 95% bootstraps over subjects.

| protocol | threshold rule | accuracy (CI) | bal. acc | recall | precision | F1 | false alarms | AUC | TP FN FP TN |
|---|---|---|---|---|---|---|---|---|---|
| NEW primary: leave one subject out, plus UR/GMDCSA24/Le2i | best balanced accuracy (headline) | 0.96 (0.93-0.99) | 0.96 | 0.96 | 0.96 | 0.96 | 0.04 | 0.984 | 48 2 2 48 |
| same | recall >= 0.85 | 0.94 (0.89-0.99) | 0.94 | 0.88 | 1.00 | 0.94 | 0.00 | 0.984 | 44 6 0 50 |
| NEW secondary: no CAUCAFall in training | best balanced accuracy (headline) | 0.72 (0.64-0.80) | 0.72 | 0.44 | 1.00 | 0.61 | 0.00 | 0.978 | 22 28 0 50 |
| same | recall >= 0.85 | 0.96 (0.92-1.00) | 0.96 | 0.96 | 0.96 | 0.96 | 0.04 | 0.978 | 48 2 2 48 |
| OLD, earlier held-out read (cross-dataset) | its own training threshold | 0.82 | 0.82 | 0.78 | 0.85 | 0.81 | 0.14 | 0.906 | 39 11 7 43 |
| OLD, as in the demo (cross-dataset) | 0.650 | 0.77 | 0.77 | 0.60 | 0.91 | 0.72 | 0.06 | - | - |

- 90% reached: yes on the primary protocol. That protocol trains on other people recorded in the SAME rooms and camera, so
  it does not show the model works in a new place.
- Cross-dataset: the ranking is much better (AUC 0.906 -> 0.978), but the pre-declared headline threshold did not transfer
  (0.72). The 0.96 row is the other pre-declared threshold; quote both or neither, never only the 0.96.
- CAUCAFall had been scored several times before this run, so it is no longer a fresh test set.
- What changed: a stronger pose model (yolov8m) and 49 time-course features instead of 9 (chosen inside the folds: rich
  features in 9 of 10, yolov8m in 10 of 10). No ablation beyond that, so their separate effects are not measured.
- Not tried, although planned: a small temporal network and probability calibration.
- NOT put into the demo: the candidate trained on everything flags 106 of 136 tracked people on 0.67 h of normal
  surveillance footage (MEVA). The current fall model flagged 0 there. Staged data does not carry over to real footage.

## Suspicious activity, UCF-Crime (finished; sources outputs/overnight/ucf_cv.json, ucf_test.json)
Task: normal vs anomalous, one score per video, authors' test list (chosen classes). One read, pre-registered (commit d9fd6dd).

| model, protocol | n | accuracy | bal. acc (95% CI) | recall | precision | F1 | false alarms | AUC | TN FP FN TP | majority |
|---|---|---|---|---|---|---|---|---|---|---|
| NEW scene MIL (CLIP + VideoMAE), test | 196 | 0.934 | 0.884 (0.82-0.94) | 0.787 | 0.925 | 0.851 | 0.020 | 0.959 | 146 3 10 37 | 0.760 |
| OLD per-person CNN-LSTM, test at threshold 0.895 | 197 | 0.848 | 0.747 | 0.553 | 0.743 | 0.634 | 0.060 | - | - | 0.761 |
| NEW, out-of-fold on training videos (chooses the model) | 550 | 0.929 | 0.931 (0.91-0.95) | 0.923 | 0.964 | 0.943 | 0.060 | 0.979 | 187 12 27 324 | 0.638 |

- 90% reached: NO on balanced accuracy (0.884) and recall (0.787). Accuracy alone is 0.934, but "normal" for everything
  already scores 0.760, so do not quote it by itself.
- The drop from 0.931 (out-of-fold) to 0.884 is mostly recall on Shoplifting: 13 of 21 test videos flagged. Others:
  Assault 3/3, Burglary 12/13, Fighting 5/5, Robbery 4/5; Normal 3/149 flagged. Per-class counts are very small.
- Ablation, out-of-fold balanced accuracy: VideoMAE alone 0.893-0.894, CLIP alone 0.919-0.927, both 0.928-0.931,
  person crops alone 0.836, both + person 0.924. CLIP features did most of the work; attention pooling was no better
  than top-3.
- Earlier reads of this test list: e3_ucf, e4_person_crime, e4_person_live_threshold.
- A first run stopped with no result: the 200 training normals were missing from the extraction. They were added
  (the same 200 videos the old features used) and the protocol was otherwise unchanged.
- NOT put into the demo: it scores whole videos (32 segments), not 5 s live windows, gives no per-person evidence or
  crime category, and has no threshold tuned for windows. The demo keeps the per-person model.

## 6. Failures, limits and bookkeeping
- Not reached: suspicious activity on balanced accuracy and recall; falls across datasets at the headline threshold.
- Not in either demo: the new fall model (false alarms on surveillance video) and the UCF scene model (whole videos only).
- Test sets are not fresh. RWF test had been read on 16 Dec (twice), 18 Dec and 20 Dec; UCF test list by e3_ucf,
  e4_person_crime and e4_person_live_threshold; CAUCAFall about four times. Tonight: one read of RWF test and one of
  UCF test, each after a committed pre-registration. CLAUDE.md said no further RWF reads; your overnight instruction
  replaced that. No demo choice or threshold was made on test data.
- The violence pre-registration committed before the read (commit 3102432, 05:17) is docs/PREREG_overnight.md. The same
  text in outputs/overnight/PREREG.md, the path your rule names, was only committed after the read.
- RWF is one dataset from web surveillance footage; 96% there does not show it works on a campus camera.
- The first thresholds of demo-new (0.519 / 0.946) were computed with a scorer whose frame preparation differed from
  training. Fixed (parity with Kaggle within 0.005 on 3 training clips) and recomputed under the same rule; test numbers
  were computed on Kaggle and are not affected.
- The first UCF cross-validation crashed without a result because 200 training normals were missing.
- Not done from the plan: EMA and mixup for violence; a small temporal network and calibration for falls; frame decoding
  in a separate CPU kernel (it ran inside the GPU jobs).
- Code changed outside the new files: `--weights` option in the cauca/le2i keypoint scripts; dashboard and demo scripts;
  scripts/evaluate.py restored after an accidental revert; the optional-modes table left the dashboard.
- Tests: 170 passed. GPU: 6.9 of the 20 hours allowed (Kaggle quota 3.93 h -> 10.79 h of 30).

## Next steps
1. Test demo-new on your own normal and staged clips; raise the violence threshold if it fires too often.
2. Falls: collect normal footage from a real camera as training negatives before using the stronger model.
3. Suspicious: decide whether a whole-video "review this recording" mode is wanted for the scene model.

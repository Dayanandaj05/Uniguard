# UniGuard results (generated)

Built by `python scripts/make_results_summary.py` from the JSON files named under each table. Do not edit by hand.

## RWF-2000 test (400 clips), first test access, 18 Dec

| | AUC | accuracy | recall | false alarms |
|---|---|---|---|---|
| MobileNetV2 frozen + BiLSTM (paper-1 baseline) | 0.830 | 0.750 | 0.760 | 26.0% |
| MobileNetV2 fine-tuned + BiLSTM | 0.874 | 0.755 | 0.705 | 19.5% |
| CATA (paper 1, live) at 0.5 | 0.873 | 0.755 | 0.695 | 18.5% |
| CATA at deployed strict threshold | 0.873 | 0.745 | 0.555 | 6.5% |
| VideoMAE fine-tuned (benchmark) | 0.990 | 0.953 | 0.965 | 6.0% |

Source: `outputs/results/final_rwf_test.json`

## RWF-2000 test, second test access (E13): AUC

| | AUC |
|---|---|
| CATA | 0.873 |
| CLIP-CATA (frozen CLIP + our CATA head) | 0.924 |
| CATA + CLIP-CATA ensemble | 0.918 |

Source: `outputs/experiments/2026-12-20_e13_second_test/summary.json`

## RWF-2000 test, second test access (E13): at frozen thresholds

| | threshold | accuracy | recall | false alarms |
|---|---|---|---|---|
| Ensemble (standard) | 0.865 | 0.790 | 0.690 | 11.0% |
| Ensemble (strict) | 0.967 | 0.770 | 0.580 | 4.0% |
| CATA (standard) | 0.691 | 0.752 | 0.675 | 17.0% |
| CATA (strict) | 0.959 | 0.745 | 0.555 | 6.5% |

Source: `outputs/experiments/2026-12-20_e13_second_test/summary.json`

## Our RWF validation split (256 clips): backbones under our CATA head, mean of 3 seeds

| | mean val AUC |
|---|---|
| frozen CLIP ViT-B/16 + CATA head | 0.9351 |
| frozen DINOv2-base + CATA head | 0.9066 |
| frozen DINOv2-small + CATA head | 0.8985 |
| CLIP ViT-B/16, last 2 blocks fine-tuned (E14) | 0.9679 |
| DINOv2-base, last 2 blocks fine-tuned (E14) | 0.9655 |

Source: `cache/kaggle_runs/e14-ft-clip/out/e14_clip_b16.json`, `cache/kaggle_runs/e14-ft-dinov2/out/e14_dinov2_base.json`, `outputs/experiments/2026-12-19_e5_backbones/summary.json`

## RLVS test (300 clips, cross-dataset, never trained on): violence

| | recall | false alarms |
|---|---|---|
| CATA at live standard threshold | 0.840 | 15.3% |
| CATA + CLIP-CATA ensemble | 0.867 | 4.0% |
| Fine-tuned CLIP + CATA head (E15b, optional mode) | 0.967 | 6.0% |
| Fine-tuned DINOv2 + CATA head (E15) | 0.900 | 12.0% |

Source: `outputs/experiments/2026-12-20_e12_rlvs_ensemble/summary.json`, `outputs/experiments/2026-12-20_e15_dinov2_ft/rlvs.json`, `outputs/experiments/2026-12-20_e15b_clip_ft/rlvs.json`

## Our RWF validation, threshold at 10% of its non-fights for every scorer (E15b); MEVA and tuning alerts replayed

| | val AUC | recall at 10% FA | MEVA alerts | normal tuning clips alerted |
|---|---|---|---|---|
| CATA (live) | 0.912 | 0.752 | 0 | 5.9% |
| Fine-tuned CLIP + CATA head | 0.972 | 0.917 | 0 | 0.0% |
| Fine-tuned CLIP + CATA ensemble | 0.956 | 0.848 | 0 | 2.4% |

Source: `outputs/experiments/2026-12-20_e15b_clip_ft/summary.json`

## Falls: 230 staged clips, leave one subject out; MEVA normal footage (0.67 h)

| | AUC | recall at 5% FA | recall at 10% FA | MEVA fall alerts |
|---|---|---|---|---|
| yolov8n-pose (live) | 0.875 | 0.376 | 0.523 | 0 |
| yolov8m-pose | 0.903 | 0.459 | 0.578 | 0 |

Source: `outputs/experiments/2026-12-19_e7_pose_models/summary.json`, `outputs/experiments/2026-12-20_e10_fall_v8m/summary.json`

## Deployed pipeline (strict setting) on RWF-2000 test, first access

| | precision | recall | false alarms |
|---|---|---|---|
| Violence alert | 0.895 | 0.555 | 6.5% |
| Suspicious alert | 0.779 | 0.475 | 13.5% |
| Distress alert | 0.286 | 0.010 | 2.5% |
| Any alert | 0.793 | 0.690 | 18.0% |

Source: `outputs/results/final_rwf_test.json`

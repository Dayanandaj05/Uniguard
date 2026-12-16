# UniGuard Project Plan

Checklist derived from `CONTEXT.md` sections 16 (Seven-day schedule) and 23 (Human-only to-dos), with Day 0 and Day 1 patches applied.

---

## Human-Only To-Dos (CONTEXT.md Section 23)

- [ ] Email the RWF-2000 agreement today (official access); meanwhile consider the HF mirror after a license check.
- [ ] Check free space on the Mac internal disk.
- [ ] Windows drive fill and verification (section 11).
- [ ] Create the Telegram bot via BotFather; store the token as an environment variable (`TELEGRAM_BOT_TOKEN`, never in git).
- [ ] Film distress clips with consent (tuning set + held-out test set), keep them on the Mac (not on the drive).
- [ ] State real hours per day so the plan can be re-scoped if needed.
- [ ] Verify every reported number; be ready to explain every component in a viva.

---

## Seven-Day Schedule (CONTEXT.md Section 16 + Section 21 Patches)

### Day 0: Setup & Drive Prep
- [ ] Email RWF-2000 dataset agreement to the authors.
- [ ] Check free internal disk space on the Mac (must be outside iCloud-synced folders like Desktop/Documents).
- [ ] Windows drive fill (`CONTEXT.md` section 11):
  - [ ] Confirm ~60 GB free space on the external NTFS drive.
  - [ ] Turn off Windows Fast Startup and run `chkdsk <DRIVE>: /f`.
  - [ ] Create `uniguard_data/{rwf2000, ucf_crime/zips, ucf_crime/extracted, MANIFEST}`.
  - [ ] Download RWF-2000 / selected UCF-Crime zips using Windows scripts (Appendix A1–A3).
  - [ ] Extract UCF zips on Windows with 7-Zip (Appendix A4).
  - [ ] Generate `MANIFEST/manifest.csv` (Appendix A5) and Safely Remove Hardware.
- [x] Initialize repo layout, `.gitignore`, `configs/default.yaml`, `OFFLINE_RULES.md`, `PLAN.md`, `README.md`, `requirements.txt`.
- [x] Create Python 3.11 `.venv`, install `requirements.txt`, disable Ultralytics telemetry (`yolo settings sync=False`), and pass `pytest -q` + `scripts/check_env.py` (MPS check).
- [ ] Create Telegram bot via BotFather and export token to environment.

### Day 1: Front-End, Drive Verification & Feature Extraction
- [ ] Mount NTFS drive read-only on Mac (`mount | grep /Volumes/`), symlink `data/` -> `/Volumes/<DriveName>/uniguard_data`, and run `python scripts/verify_dataset.py data` (0 missing, 0 size mismatches).
- [ ] Delete `ucf_crime/zips` on Windows only after verification passes.
- [ ] Build front-end (`src/frontend/`: YOLOv8 person detection + tracker + YOLOv8-pose) and verify on a sample video with boxes, track IDs, and skeletons drawn via OpenCV.
- [ ] Film consented distress clips (fall, crouch, hands over face, normal) and split into tuning + held-out test sets on the Mac.
- [ ] Build window sampler & frozen MobileNetV2 + motion-energy feature extractor (`src/ingest/`, `src/features/`) with RWF-2000 train/val split by source video (~85/15); run extraction overnight.

### Day 2: Pretrained Violence Expert & Baseline Evaluation
- [ ] Evaluate pretrained VideoMAE violence checkpoint (verify license & train/test overlap) on official RWF-2000 `val/` (test set only).
- [ ] Save first real RWF-2000 baseline metrics to `outputs/results/` (with `"data_source"` metadata).

### Day 3: Trained Violence Head (Tier 2 — BiLSTM + CATA-Style Attention)
- [ ] Implement and train scene heads on cached features (early stopping on carved validation AUC, 3 seeds):
  - [ ] (a) BiLSTM + mean pooling
  - [ ] (b) BiLSTM + standard temporal attention
  - [ ] (c) BiLSTM + motion-aware CATA-style attention
- [ ] Run E1 ablation script and save table to `outputs/results/`.

### Day 4: Distress Rules, Fusion, State Machine & End-to-End Pipeline
- [ ] Implement COCO 17-keypoint distress rules (`src/experts/`) and tune thresholds on the tuning set only (never on held-out test clips).
- [ ] Implement logistic-regression fusion (`src/fusion/`), alert state machine (Normal / Potential / Critical with hysteresis & 30s cooldown), and heuristic track attribution.
- [ ] Wire `scripts/run_pipeline.py` end to end: one command produces alerts JSON from video.

### Day 5: Explainability Renderer, Alerts & Demo UI
- [ ] Implement explanation renderer (`src/xai/`): CV2 boxes/skeletons, colour-coded banner, score timeline, templated rationale from real signals.
- [ ] Implement evidence clip saver, Telegram alert integration, operator-approved suspect review queue, and Streamlit dashboard (if within time budget).
- [ ] Run end-to-end demo on 5+ videos including at least one failure case.

### Day 6: Full Evaluation & Code Freeze
- [ ] Run E2 (own vs VideoMAE vs fused), E4 (distress rules on held-out clips), E5 (full system vs single experts), E8 (FPS on M4 & false alarms/hour).
- [ ] Run failure-case analysis (10 worst false positives / false negatives).
- [ ] Freeze Tier 1+2 code (attempt Tier 3 UCF MIL / Grad-CAM / emotion cue only if all prior gates pass).

### Day 7: Report, Slides & Claim Audit
- [ ] Audit every number in report/slides against `outputs/results/` JSON/CSV files.
- [ ] Finalize `README.md`, slides, report, and backup demo video recording.
- [ ] Rehearse viva explanations for every module and limitation.

---

## Binding Evaluation & Model-Selection Rules

- **Operating points:** Compute two thresholds on validation—**max-F1** (stored in `e1_*.json`) and **max balanced accuracy**—and report both on test. **ROC-AUC** is the headline comparison metric.
- **Variant for fusion:** Pick the variant with the highest mean validation AUC (`attn`: `0.8503 ± 0.0048` vs `cata`: `0.8484 ± 0.0027`, `mean`: `0.8448 ± 0.0072` — a coin-flip margin). State honestly in the report that the variants are tied; do not pick `cata` just to match the paper's narrative.
- **Flip augmentation:** Adopt flip augmentation only if it raises mean validation AUC by clearly more than the seed std (> ~0.01); otherwise keep it off (`use_flip=False`).


# UniGuard: instructions for the coding agent

## 1. Project overview
- UniGuard unifies three PSG College of Technology papers into one explainable pipeline for multi-category abnormal behaviour in surveillance video:
  - P1: Context-Aware Temporal Attention MobileNetV2-LSTM, violence (Gayathri K., Chitra A.; only the abstract was available).
  - P2: Multi-modal distress detection (face emotion + pose rules + Telegram alerts).
  - P3: Explainable suspicious-activity recognition (YOLOv8 + DeepSORT + CNN-LSTM + Grad-CAM).
- Owner: Daya, MCA, PSG Tech. Deadline: end of Dec 2026 (about one week of working time left as of 15 Dec).
- Hours per day and exact submission date: not sure I work whenever I can so just have a sequential work flow.
- Tiers: T1 = front-end, pretrained expert, pose rules, fusion, alerts, demo. T2 = own BiLSTM + CATA-style head. T3 = UCF MIL, Grad-CAM, emotion. T3 stays parked until T1 passes its checks.

## 2. Source of truth
- `UniGuard_MASTER_CONTEXT_v2.md`. In the repo root it is saved as `CONTEXT.md` (titled "MASTER CONTEXT v2"); no file under the longer name was there on 16 Dec.
- Read it before any non-trivial task. Do not edit it unless asked.
- If this file and it disagree, ask; do not guess.

## 3. Environment
- MacBook Air M4, fanless, PyTorch MPS, no CUDA. `device = mps if available else cpu`. Python 3.11 venv at `.venv`.
- Repo is `~/unigaurd` (the folder is spelled "unigaurd"; code and docs say "uniguard").
- External NTFS disk is READ-ONLY on the Mac and unused so far (the `data/` symlink is not created: TODO). Never write inside `data/`.
- All caches, checkpoints, outputs and the HF cache live inside the repo (`cache/`, `outputs/`, `weights/`).
- Weights: YOLO in `weights/` (yolov8n.pt, yolov8n-pose.pt); MobileNetV2 in `~/.cache/torch/hub/checkpoints`.

## 4. Where work runs
- Kaggle notebooks do the heavy and online jobs. Colab was abandoned (GPU quota; changing runtime wiped `/content`).
- Dataset: RWF-2000 Kaggle copy, 2,000 clips, `train/` 800 Fight + 800 NonFight, `val/` 200 + 200.
  - Slug used: `vulamnguyen/rwf2000` (from the Kaggle notebooks). Provenance unverified; the official release needs an author agreement.
  - Find the root with `glob("/kaggle/input/**/train/Fight")`; the root is the folder containing `train/` and `val/`.
- Preprocessing ran as a committed Kaggle run (Save & Run All). Its output was downloaded as `uniguard_out.zip` and unzipped to `cache/uniguard_out/`.
- Committed output is NOT in `/kaggle/working` of a new session; attach it via Add Input > Your Work and copy it.
- Pretrained VideoMAE scoring ran on Kaggle CPU, about 3.6 s per clip (needs Internet on, dataset attached, preprocessing output attached for `rwf_split.csv`). Notebooks are in `kaggle/`.
- Local Mac: BiLSTM training (about 5 s per run on CPU), the frozen test evaluation, pose rules, fusion, front-end on local clips, demo.

## 5. Architecture
- Windows: 5 s, stride 2.5 s, 16 uniform frames at 224x224 (an RWF clip is one window). Matches the CONTEXT spec.
- Scene features: frozen ImageNet MobileNetV2, 1280-d per frame, float16, plus motion energy (mean abs grayscale diff / 255, length 16). Cheap to cache; P1 fine-tunes, ours does not (state as a deviation).
- Own violence head: BiLSTM (128/dir, dropout 0.4), variants `mean`, `attn`, `cata` (attention + motion-energy embedding; our own reading of P1's abstract).
- Pretrained expert: `lmazzon70/videomae-base-short-finetuned-rwf2000` as a reference baseline (Fight = label index 0). Training data is undocumented, so it is not a clean comparison.
- Front-end: YOLOv8-pose as the single person detector plus deep-sort-realtime (boxes and 17 COCO keypoints), `src/frontend/tracks.py`. Built and used by every module.
- Pose rules (T1): fall, crouch, hands-over-face, aggressive motion on COCO-17; thresholds in `configs/pose_rules.yaml`, tuned on the tuning clips only. Missing keypoints give "unknown", never "safe".
- Live decision path (since 17 Dec): per-module alerts, no learned fusion. Violence = paper-1 CATA (`weights/cata_rwf.pt`), distress = posture rules + fall classifier, suspicious = paper-3 per-person CNN-LSTM; `src/app/pipeline.py` `analyse()` feeds the alert state machine. The logistic fusion and VideoMAE are comparisons only. Thresholds: false-alarm budget presets in `configs/alert_presets.json` (standard 10% is live in the config files, strict 5%). An optional VideoMAE confirmation of CATA alerts (`src/experts/violence_confirm.py`, `configs/violence_confirm.json`) is OFF: it failed its pre-declared adoption rule.
- Alerts: Normal / Potential / Critical state machine (2-window persistence, hysteresis, 30 s cooldown, dedupe); since 23 Dec violence, falls and suspicious activity keep separate states (`src/app/pipeline.py`); attribution is heuristic and labelled so; Telegram is dry-run by default.
- Demo builds: tag `demo-today` + `configs/demo_new.yaml` shows fine-tuned VideoMAE for violence (CATA is its fallback and `configs/demo.yaml`). Live-camera work is on branch `live-v2` (`docs/build/`).
- Explainability: annotated MP4 from real signals, per-alert evidence (tagged clip, person image, Grad-CAM heatmap; `src/actions/evidence.py`, `src/xai/`). No free-form generated text.
- Excluded: gender inference (decided 18 Dec: skipped for ethical and accuracy reasons; state it as left out). Emotion CNN is trained (FER-2013) but not used in alerts (no signal on our distress clips).

## 6. Repo layout (as set up so far)
- `OFFLINE_RULES.md`: rules for agents (no web, synthetic-data and test-set rules).
- `PLAN.md`: checkbox plan from CONTEXT sections 16 and 23.
- `configs/default.yaml`: paths, window settings, seed 42, `data_root_readonly`.
- `src/common/paths.py`: config loader; refuses outputs inside `data_root`.
- `src/models/violence_head.py`: BiLSTM head (`mean`, `attn`, `cata`).
- `src/eval/{metrics,analysis,cost}.py`: metrics and thresholds; failure and attention analysis; latency and parameter count.
- `src/person/pose_rules.py`: COCO-17 distress rules.
- `src/fusion/{fusion,alerts,attribution}.py`: logistic-regression fusion, alert state machine, heuristic attribution.
- `src/actions/{alert_record,telegram}.py`: alert JSON and Telegram sender (dry-run by default).
- `src/app/{pipeline,dashboard}.py`: video-to-alerts and the Streamlit interface. `src/experts/{distress,suspicious,person_clips,emotion,violence_confirm}.py`, `src/features/{windows,runtime,videomae}.py`, `src/frontend/tracks.py`, `src/xai/{gradcam,render}.py`, `src/models/{violence_head,cata,person_crime}.py`, `src/person/fall_classifier.py`. (`src/ingest/` is still empty.)
- `scripts/{fall_more_data,le2i_keypoints,train_cata_distill,eval_posture_cues,rwf_duplicate_check,eval_confirm}.py`: 18 Dec comparisons, each with its adoption rule in the commit before results (none adopted except the speed work).
- `scripts/predict.py`: inference with a trained head checkpoint. `scripts/eval_pose_rules.py`: pose-rule evaluation on labelled keypoint JSON.
- `scripts/eval_videomae.py`: first-prompt VideoMAE script, separate from the Kaggle one.
- `scripts/preprocess_rwf.py`, `scripts/eval_pretrained_videomae.py`: the Kaggle preprocessing and VideoMAE scoring scripts.
- `scripts/eval_videomae_metrics.py`: thresholds (validation only) and metrics for the saved VideoMAE predictions.
- `scripts/prepare_distress_clips.py`: builds tuning/test clips from the public fall datasets in `cache/distress/raw/`.
- `scripts/check_env.py`: env and MPS check. `scripts/verify_dataset.py`: manifest check for the NTFS drive.
- `scripts/train_violence_kaggle.py`: the training script actually used (train + our validation only, never opens test).
- `scripts/train_violence.py`, `scripts/evaluate.py`: first-prompt versions, never run on real data; may expect different `.npz` keys.
- `scripts/eval_test.py`: frozen test evaluation (see Commands).
- `cache/uniguard_out/rwf_features/{train,test}.npz`: cached features. `splits/rwf_split.csv`: path,label,group,split. `results/`, `ckpt/`: the 9 no-flip runs (backups `results_noflip`, `ckpt_noflip`, `results_flip`, `ckpt_flip`).
- `outputs/results/`: test predictions, tables, `e1_test_summary.json`, `failure_cases.csv`, `test_access_log.csv`.
- `tests/`, `requirements.txt`, `.gitignore` (ignores cache/, outputs/, weights, .env).

### Changes since this layout was written (17 Dec)
- (Superseded the same day by section 5: live alerts are per-module CATA / posture + fall classifier / per-person CNN-LSTM.) Fine-tuned VideoMAE (`weights/videomae_finetuned.pt`, Kaggle `finetune-vmae`) is a benchmark and the optional, OFF confirmation; learned fusion and the BiLSTM head are comparisons only.
- New: `src/app/dashboard.py` (Streamlit), `src/actions/evidence.py`, `src/xai/gradcam.py`, `src/experts/emotion.py`, `scripts/{kaggle_job,finetune_videomae,final_rwf_test,ucf_features,train_mil,train_emotion,build_showcase}.py`.
- Held-out sets already used once: CAUCAFall, GMDCSA24 subjects 1 and 4, UTD/KTH test subjects. Do not tune on them.

## 7. Commands
```
cd ~/unigaurd && source .venv/bin/activate
pip install -r requirements.txt && pytest -q
python scripts/check_env.py                       # expect mps True
python scripts/train_violence_kaggle.py --out cache/uniguard_out                      # 3 variants x seeds 0,1,2
python scripts/train_violence_kaggle.py --out cache/uniguard_out --variants cata --seeds 0   # note: --seeds, plural
python scripts/eval_test.py --out cache/uniguard_out --res_out outputs/results --hyperparameters_frozen
```
- `eval_test.py` has ALREADY been run once. Do not run it again; a rerun needs `--allow_rerun` and a note in the report.
- End to end: `python scripts/run_pipeline.py VIDEO --out DIR [--preset strict|standard]`; interface: `streamlit run src/app/dashboard.py`; install check: `python scripts/verify_install.py`.
- Kaggle jobs: `python scripts/kaggle_job.py --user dayanandaj --name NEW_NAME [--datasets ...] [--kernels ...] -- scripts/X.py` (the job clones the pushed repo at HEAD; commit and push first; names must be new).


## 8. Current status
- The live status (DONE / IN PROGRESS / NEXT) is in `STATUS.md`, imported below so it is loaded every session:

@STATUS.md

- Update `STATUS.md`, not this file, when work moves on.

## 9. Decisions and gotchas (do not revisit)
- Official RWF `val` is the TEST set; our validation is carved from train by source group. It has been read five times: 16 Dec (BiLSTM heads; VideoMAE), 18 Dec (frozen system), 20 Dec (E13 ensemble) and 23 Dec (overnight VideoMAE, pre-registered, `docs/PREREG_overnight.md`). No further reads; never tune on it.
- Every experiment commits its adoption rule (docs/IMPROVE_PLAN.md) before its results; a missed rule means not adopted, even if the numbers look better. Optional modes (`--violence-model vit` = fine-tuned CLIP + CATA head, the accurate one since E15b; `--violence-model ensemble` superseded; `--accurate-falls`; `--high-accuracy`) stay off by default (decided 20 Dec: CATA stays the default as the paper-1 reproduction; the fine-tuned CLIP is shown as the improvement).
- Frozen: no flips; `attn` is the variant for fusion (best mean val AUC; report all three as tied); thresholds from validation only (max-F1 and max balanced accuracy).
- VideoMAE rules: reject if val AUC < 0.70; if val AUC exceeds test AUC by more than 0.05, treat it as leaky and use grouped CV for fusion.
- Rejected checkpoints: `DanJoshua/videomae_v1_rwf-2000` (labels are filenames, likely saw test clips) and the MoViNet backup (TF only, no licence).
- Colab unzip failed on 33 files with corrupted names ("File name too long"); Kaggle lists all 2,000 clips as-is.
- Kaggle: no internet means the MobileNetV2 weight download fails; `%%writefile` needs the folder to exist; `--limit 10` takes only NonFight files (timing only).
- Running the flip experiment overwrites `results/` and `ckpt/`; restore from the `*_noflip` backups. `eval_test.py` refuses flip-trained results.
- A Kaggle token was pasted into chat earlier. TODO: confirm it was revoked. Never put tokens in files or git.
- Cluster bootstrap is over source groups; McNemar ignores group correlation (state it).
- Distress data: own clips are the main set; web clips only if licensed (CC, public domain, research terms), staged, no minors, no real injuries. Report them separately.

## 10. Working rules
- Plan before any big change; keep changes small and runnable; show real command output.
- Fixed seeds (config seed 42; model seeds 0, 1, 2).
- Every metric comes from a script that writes JSON/CSV to `outputs/` with a `data_source` field. Never hard-code or invent numbers. Synthetic data is for tests only (tmp_path), never in `outputs/results/`.
- Never open `test.npz` or `preds_test_*`, never edit `cache/uniguard_out/results|ckpt|splits`; new experiments use new filenames.
- No new heavy dependencies without asking. No web browsing or downloads unless asked.
- Type hints and docstrings; unit test every rule-based component; Daya must be able to explain the code in a viva.
- Claims: no state-of-the-art claims; state limitations plainly.

## 11. Session routine
- Start: read `STATUS.md`, name the one NEXT item for this session, plan it, and wait for my OK.
- During: one item at a time; run it, show the real output, then move on.
- End (or when I say "wrap up"): update `STATUS.md` (move items between DONE / IN PROGRESS / NEXT, add new results with the file they came from) and list any commands I still need to run on Kaggle.
- Edit `CLAUDE.md` only for lasting changes (a new frozen decision, gotcha or command), and tell me when you do.
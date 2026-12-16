# UniGuard: instructions for the coding agent

## 1. Project overview
- UniGuard unifies three PSG College of Technology papers into one explainable pipeline for multi-category abnormal behaviour in surveillance video:
  - P1: Context-Aware Temporal Attention MobileNetV2-LSTM, violence (Gayathri K., Chitra A.; only the abstract was available).
  - P2: Multi-modal distress detection (face emotion + pose rules + Telegram alerts).
  - P3: Explainable suspicious-activity recognition (YOLOv8 + DeepSORT + CNN-LSTM + Grad-CAM).
- Owner: Daya, MCA, PSG Tech. Deadline: end of Dec 2026 (about one week of working time left as of 15 Dec).
- Hours per day and exact submission date: TODO (not given yet).
- Tiers: T1 = front-end, pretrained expert, pose rules, fusion, alerts, demo. T2 = own BiLSTM + CATA-style head. T3 = UCF MIL, Grad-CAM, emotion. T3 stays parked until T1 passes its checks.

## 2. Source of truth
- `UniGuard_MASTER_CONTEXT_v2.md` (earlier prompts call it `CONTEXT.md`; TODO: confirm a copy is in the repo root).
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
  - Slug used: TODO (candidates were `vulamnguyen/rwf2000`, `daniazehra/rwf-2000`; not recorded). Provenance unverified; the official release needs an author agreement.
  - Find the root with `glob("/kaggle/input/**/train/Fight")`; the root is the folder containing `train/` and `val/`.
- Preprocessing ran as a committed Kaggle run (Save & Run All). Its output was downloaded as `uniguard_out.zip` and unzipped to `cache/uniguard_out/`.
- Committed output is NOT in `/kaggle/working` of a new session; attach it via Add Input > Your Work and copy it.
- Pending on Kaggle: pretrained VideoMAE scoring (needs Internet on, dataset attached, preprocessing output attached for `rwf_split.csv`).
- Local Mac: BiLSTM training (about 5 s per run on CPU), the frozen test evaluation, pose rules, fusion, front-end on local clips, demo.

## 5. Architecture
- Windows: 5 s, stride 2.5 s, 16 uniform frames at 224x224 (an RWF clip is one window). Matches the CONTEXT spec.
- Scene features: frozen ImageNet MobileNetV2, 1280-d per frame, float16, plus motion energy (mean abs grayscale diff / 255, length 16). Cheap to cache; P1 fine-tunes, ours does not (state as a deviation).
- Own violence head: BiLSTM (128/dir, dropout 0.4), variants `mean`, `attn`, `cata` (attention + motion-energy embedding; our own reading of P1's abstract).
- Pretrained expert: `lmazzon70/videomae-base-short-finetuned-rwf2000` as a reference baseline (Fight = label index 0). Training data is undocumented, so it is not a clean comparison.
- Front-end (T1): YOLOv8-pose as the single person detector plus deep-sort-realtime (pose gives boxes and 17 COCO keypoints). TODO: not yet built or confirmed.
- Pose rules (T1): fall, crouch, hands-over-face, aggressive motion on COCO-17; thresholds in `configs/pose_rules.yaml`, tuned on the tuning clips only. Missing keypoints give "unknown", never "safe".
- Fusion (T1): logistic regression predicting P(abnormal), trained only on carved validation rows plus distress tuning and normal clips. Category = dominant expert. Grouped-CV fallback if the pretrained expert looks leaky.
- Alerts: Normal / Potential / Critical state machine (2-window persistence, hysteresis, 30 s cooldown, dedupe); attribution is heuristic and labelled so; Telegram is dry-run by default.
- Explainability: annotated MP4 from real signals (attention timeline, pose overlay, templated rationale). No free-form generated text. Grad-CAM is T3.
- Excluded: gender inference (ethics, unused by P2's rules). Emotion is optional T3.

## 6. Repo layout (as set up so far)
- `OFFLINE_RULES.md`: rules for agents (no web, synthetic-data and test-set rules).
- `PLAN.md`: checkbox plan from CONTEXT sections 16 and 23.
- `configs/default.yaml`: paths, window settings, seed 42, `data_root_readonly`.
- `src/common/paths.py`: config loader; refuses outputs inside `data_root`. `src/` also has other packages from the first prompts; TODO (Claude Code): list real contents here.
- `scripts/check_env.py`: env and MPS check. `scripts/verify_dataset.py`: manifest check for the NTFS drive.
- `scripts/train_violence_kaggle.py`: the training script actually used (train + our validation only, never opens test).
- `scripts/train_violence.py`, `scripts/evaluate.py`: first-prompt versions, never run on real data; may expect different `.npz` keys.
- `scripts/eval_test.py`: frozen test evaluation (see Commands).
- `cache/uniguard_out/rwf_features/{train,test}.npz`: cached features. `splits/rwf_split.csv`: path,label,group,split. `results/`, `ckpt/`: the 9 no-flip runs (backups `results_noflip`, `ckpt_noflip`, `results_flip`, `ckpt_flip`).
- `outputs/results/`: test predictions, tables, `e1_test_summary.json`, `failure_cases.csv`, `test_access_log.csv`.
- `tests/`, `requirements.txt`, `.gitignore` (ignores cache/, outputs/, weights, .env).
- Not in the repo yet: the Kaggle `preprocess_rwf.py` and `eval_pretrained_videomae.py` (they exist only in Kaggle notebooks; TODO save them here).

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
- Demo / end-to-end video command: TODO (front-end and runtime scorer not built yet).


## 8. Current status
- The live status (DONE / IN PROGRESS / NEXT) is in `STATUS.md`, imported below so it is loaded every session:

@STATUS.md

- Update `STATUS.md`, not this file, when work moves on.

## 9. Decisions and gotchas (do not revisit)
- Official RWF `val` is the TEST set; our validation is carved from train by source group. Test was used once; never tune on it.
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
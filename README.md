# UniGuard

A unified, explainable framework for abnormal behaviour in recorded surveillance video, combining three
PSG College of Technology papers. A student prototype: it raises alerts for a person to check and is not
real time (about 7 to 9 frames per second on 720p clips on a MacBook Air M4, measured by `scripts/benchmark_pipeline.py` on three clips).

## How it works

YOLOv8-pose and DeepSORT find and track people once; three modules then look at each 5-second window.

| Module | Source idea | What it does |
|---|---|---|
| Violence | Context-aware temporal attention (MobileNetV2 + BiLSTM) | Scores the whole window |
| Distress | Multi-modal distress detection | Posture rules (lying, hands over face, raising hands) and a learned fall classifier |
| Suspicious activity | YOLOv8 + DeepSORT + CNN-LSTM + Grad-CAM | Scores each tracked person |

Violence, distress and suspicious activity keep separate alert states, so one never hides another; continuous
suspicious behaviour is one incident even when the tracker changes the person's ID. In the annotated video a fall or
posture turns the banner from the frame it is first seen, not from the start of its 5-second window.

Alerts are Normal, Potential or Critical. Each keeps a tagged clip, an image of the person where one can be
singled out, a heatmap where the model produces one, and the rule or score that fired. They go to a review
queue, with optional Telegram messages.

Face emotion and gender from the second paper are left out of alerts (emotion is trained but unused; gender is not built): the emotion cue did not separate falls
from normal activity, and gender adds an ethical risk without being used by any rule.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
streamlit run src/app/dashboard.py                       # interface
python scripts/run_pipeline.py video.mp4 --out outputs/x # command line (add --preset strict for fewer false alarms)
python scripts/verify_install.py                         # checks packages, weights, thresholds, one clip
```

Two alert settings: standard (10% of normal clips may raise a false alarm; the default) and strict (5%, fewer
false alarms and more missed events). Both are in `configs/alert_presets.json` and in the dashboard.

Model weights are not in the repository. They go in `weights/`: the YOLOv8 files, `cata_rwf.pt`
(`scripts/train_cata.py`) and `person_crime.pt` (`scripts/person_ucf.py` then `scripts/train_person_crime.py`).

## Watch a camera (tag `mission-final`)

    scripts/live.sh --source webcam:0                    # or "rtsp://USER:PASSWORD@HOST/STREAM"
    scripts/live.sh --source file:VIDEO.mp4 --loop       # a file replayed in real time as a camera
    scripts/live.sh                                      # no camera: review recordings only

Then open http://127.0.0.1:8700 (this computer only). The screens are Monitor, Incidents, Review recording,
Performance and System; keys A (acknowledge), F (full screen), M (sound on or off). Telegram is a dry run unless
`configs/live.yaml` says otherwise. The Streamlit dashboard above still works. This is a single-camera prototype.

## Results so far

This section describes the CATA system (tag `demo-safe`). The `demo-new` configuration (`configs/demo_new.yaml`) decides
violence alerts with a fine-tuned VideoMAE-Base: accuracy 0.960 (95% CI 0.942-0.977) on the RWF-2000 test, one
pre-registered read on 23 Dec of a test set that had been read before.

Each model on its own. Validation figures choose the training epoch, so they are optimistic.

| Measure | Result | Data |
|---|---|---|
| Violence with context-aware attention, ROC-AUC | 0.912 | RWF-2000 validation split (baseline 0.861, fine-tuned 0.871) |
| Violence with context-aware attention, accuracy | 0.957 | RLVS, own split, 300 test clips |
| Fine-tuned VideoMAE (benchmark only), ROC-AUC | 0.991 | RWF-2000 validation split |
| Suspicious activity, video-level ROC-AUC | 0.83 | UCF-Crime subset, authors' test list |
| Naming the crime type, macro F1 | 0.30 | Same; too weak to rely on |

At the live alert thresholds (10% false-alarm budget, switched on 18 Dec, chosen on validation and tuning clips; the strict 5% setting gave violence recall 0.70, fall 0.38, suspicious 0.41):

| Measure | Result | Data |
|---|---|---|
| Violence recall | 0.79 | RWF-2000 validation |
| Fall classifier recall | 0.52 | UR Fall and GMDCSA24, leave one subject out |
| Suspicious activity recall | 0.52 | UCF-Crime validation |
| Normal clips with any alert | 19% | 85 tuning clips; thresholds were set on these |
| Alerts on normal footage | 3 in 0.67 hours | MEVA school cameras; not used for tuning, not hand-checked |

Explanations of the violence model, deletion test on 120 validation fight clips: removing the three most
attended frames lowers the violence logit by 1.03 (random frames: 0.05); greying the hottest fifth of the
Grad-CAM lowers it by 2.17 (a random rectangle of the same size: 0.91). This shows the highlights matter to
the model, not that they are causes in the scene.

Speed with all modules on an Apple M4: about 7 to 9 frames per second on 720p video (file analysis).

RWF-2000 test of the 18 Dec system (400 clips, at the strict 5% settings; this test set was also read on 16, 20 and 23 Dec; `outputs/results/final_rwf_test.json`):

| Measure | Result |
|---|---|
| Any alert: accuracy / recall / false alarms | 0.755 / 0.69 / 18% |
| Violence alerts alone: recall / false alarms | 0.555 / 6.5% |
| Violence model (CATA) ROC-AUC | 0.873 (baseline 0.830, fine-tuned 0.874) |
| Fine-tuned VideoMAE, benchmark only, ROC-AUC / accuracy | 0.990 / 0.953 |

The CATA model scored below its validation AUC (0.912), and a fine-tuned VideoMAE scores much higher. We keep CATA
as the live violence model because the project reproduces paper 1. The VideoMAE lead is not a leak: only 9 of the 400
test clips (2.25%) have a near-duplicate in the training folder, and with them removed its AUC is 0.990 (CATA 0.868);
it also scores 0.988 AUC on RLVS, which it never saw. An optional VideoMAE confirmation of CATA alerts was evaluated
and not adopted by a rule fixed beforehand: false alarms fell from 14% to 0% on RWF validation and from 15% to 2% on
RLVS, but recall on RLVS fell by 6.7 points (limit 5). It is one config switch away (`configs/violence_confirm.json`).

## Limitations

- Few false alarms is bought with missed events: see the recall figures above.
- Fast-moving groups can be read as fights.
- Falls and distress data are staged, with few subjects. Nothing has been tested on real incidents.
- Person attribution is a heuristic. Grad-CAM and attention are not causal explanations.
- The attention design is our reading of an abstract; the authors' code and equations were not available.
- No gender or identity inference.

## Datasets

RWF-2000 (Cheng et al.), UR Fall (CC BY-NC-SA 4.0), GMDCSA24, CAUCAFall, KTH (non-commercial), UTD-MHAD,
MEVA (CC BY 4.0), UCF-Crime (Sultani et al.), FER-2013. Each keeps its own terms; no video is redistributed
here. The base VideoMAE weights are CC BY-NC 4.0, so this project is for non-commercial use.

## Layout

`src/` packages, `scripts/` command-line tools, `configs/` thresholds, `tests/` (synthetic data only).

## High-accuracy violence mode (optional)
In `configs/default.yaml` setups and demo-safe the violence alert is the paper-1 CATA model. `python scripts/run_pipeline.py VIDEO --out DIR --high-accuracy` scores each
window with the average of CATA and the fine-tuned VideoMAE instead (CATA still supplies the attention and heatmap). VideoMAE
alone reached AUC 0.99 on the RWF-2000 test against 0.87 for CATA, but its thresholds do not carry over between camera
domains, so run `python scripts/calibrate_site.py FOLDER_OF_NORMAL_CLIPS` (10 or more clips) first. On RLVS with a threshold
set on half of its normal clips, recall at about 11% false alarms was 0.80 for CATA and 0.95 for the ensemble
(`outputs/results/violence_site_calibration.json`). It is slower, and the false-alarm rate depends on how representative the
calibration footage is.

## Other optional modes (off by default; each passed a rule written before its results)
- `--violence-model vit`: our CATA head on a CLIP ViT-B/16 whose last two blocks were fine-tuned on our RWF-2000 training split
  (experiments E14, E15b). On RLVS, a dataset it never saw, it found more fights at a lower false-alarm rate than CATA
  (`outputs/experiments/2026-12-20_e15b_clip_ft/rlvs.json`, table in `docs/RESULTS.md`). A deviation from paper 1; no RWF
  test number; weights from `scripts/finetune_backbone.py` (Kaggle) and `scripts/make_vit_config.py --model clip`.
- `--violence-model ensemble`: averages CATA with a frozen CLIP ViT-B/16 backbone under our own CATA head (experiment E11, a
  deviation from paper 1). At the same 10% false-alarm budget on our RWF validation clips recall was 0.83 against 0.75 for CATA
  alone, with no extra alerts on MEVA footage (`outputs/experiments/2026-12-20_e11_clip_fair/summary.json`). Thresholds come
  from RWF validation normals, so they are not calibrated to your camera; runs CLIP on every window (slower). Not yet checked on
  a second dataset.
- `--accurate-falls`: yolov8m-pose detector with its own fall classifier (experiment E10). Leave-one-subject-out recall at 5%
  false alarms 0.46 against 0.38 for the default yolov8n, 0 fall alerts on MEVA. The pass was narrow (about 9 of 109 falls),
  tracking is about 2x slower, and the other modules were tuned on yolov8n detections
  (`outputs/experiments/2026-12-20_e10_fall_v8m/summary.json`). The classifier file is not in git; rebuild it with
  `python scripts/e10_fall_v8m.py cache && ... meva && ... finish`.

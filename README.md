# UniGuard

Explainable detection of violent behaviour and falls in surveillance video. A student prototype: it raises
alerts for a person to check, works on recorded video and is not real time.

## How it works

1. YOLOv8-pose and DeepSORT find and track people.
2. Each 5-second window gets a violence score (VideoMAE fine-tuned on RWF-2000) and a fall score
   (a classifier over pose keypoints).
3. The larger of the two drives Normal / Potential / Critical alerts.
4. The video is annotated with tracks, levels and reasons. Alerts keep a short evidence clip and go to a
   review queue, with optional Telegram messages.

Also included: a small BiLSTM violence head with Grad-CAM (research comparison), crouch and arm-motion pose
rules (logged, no alerts), and experiments on UCF-Crime categories and face emotion. These experiments do not raise alerts; the emotion cue did not separate falls from
normal activity.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
streamlit run src/app/dashboard.py                       # interface
python scripts/run_pipeline.py video.mp4 --out outputs/x # command line
```

Model weights are not in the repository. YOLOv8 pose weights go in `weights/`; the fine-tuned VideoMAE is
produced by `scripts/finetune_videomae.py`.

## Results so far

| Measure | Result | Data |
|---|---|---|
| Violence, fine-tuned VideoMAE, ROC-AUC | 0.991 | RWF-2000 validation split. The epoch was chosen on it, so it is optimistic. Test run pending. |
| Violence, BiLSTM heads, ROC-AUC | 0.82 to 0.83 | RWF-2000 official validation folder, used as test |
| Fall classifier, precision / recall | 0.85 / 0.78 | CAUCAFall, 100 clips never used for training |
| Threshold fall rule, precision / recall | 0.67 / 0.90 | Same clips |
| UCF-Crime, anomaly vs normal, ROC-AUC | 0.91 | 197 test videos, 47 of them anomalies in 5 categories |
| UCF-Crime, 6-class macro F1 | 0.33 | Weak: some classes have only 3 to 5 test videos |
| False alarms | 5 in 0.67 hours | MEVA school cameras; small sample |

## Limitations

- Fast-moving groups can be read as fights.
- Falls and distress data are staged, with few subjects. Nothing has been tested on real incidents.
- Person attribution is a heuristic. Grad-CAM and attention are not causal explanations.
- No gender or identity inference.

## Datasets

RWF-2000 (Cheng et al.), UR Fall (CC BY-NC-SA 4.0), GMDCSA24, CAUCAFall, KTH (non-commercial), UTD-MHAD,
MEVA (CC BY 4.0), UCF-Crime (Sultani et al.), FER-2013. Each keeps its own terms; no video is redistributed
here. The base VideoMAE weights are CC BY-NC 4.0, so this project is for non-commercial use.

## Layout

`src/` packages, `scripts/` command-line tools, `configs/` thresholds, `tests/` (synthetic data only).

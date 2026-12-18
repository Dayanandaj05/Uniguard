"""Build the work-diary PDF (outputs/UniGuard_work_diary.pdf). All figures are copied from outputs/results/*.json
and cache/kaggle_runs/*/out/*.json as of 2026-12-18; the final RWF test row is marked pending."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

W, H = 8.27, 11.69
NAVY, GREY = "#1f3a5f", "#555555"


class Doc:
    def __init__(self, pdf: PdfPages) -> None:
        self.pdf, self.n = pdf, 0
        self.new()

    def new(self) -> None:
        if self.n:
            self.footer()
            self.save()
        self.n += 1
        self.fig = plt.figure(figsize=(W, H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W), self.ax.set_ylim(H, 0), self.ax.axis("off")
        self.y = 0.7

    def footer(self) -> None:
        self.ax.text(0.6, H - 0.4, "UniGuard work diary (generated from result files, 18 Dec 2026)", fontsize=6.5, color=GREY)
        self.ax.text(W - 0.6, H - 0.4, f"page {self.n}", fontsize=6.5, color=GREY, ha="right")

    def need(self, h: float) -> None:
        if self.y + h > H - 0.8:
            self.new()

    def title(self, t: str) -> None:
        self.need(0.6)
        self.ax.text(0.6, self.y, t, fontsize=13, fontweight="bold", color=NAVY, va="top")
        self.y += 0.32
        self.ax.plot([0.6, W - 0.6], [self.y, self.y], color=NAVY, lw=0.8)
        self.y += 0.12

    def para(self, t: str, size: float = 8.5, bold: bool = False, indent: float = 0.0, gap: float = 0.07) -> None:
        lines = textwrap.wrap(t, int((W - 1.2 - indent) / (size * 0.0078)))
        self.need(len(lines) * size * 0.0185 + gap)
        for ln in lines:
            self.ax.text(0.6 + indent, self.y, ln, fontsize=size, va="top", fontweight="bold" if bold else "normal")
            self.y += size * 0.0185
        self.y += gap

    def bullets(self, items: list[str], size: float = 8.5) -> None:
        for it in items:
            lines = textwrap.wrap(it, int((W - 1.5) / (size * 0.0078)))
            self.need(len(lines) * size * 0.0185 + 0.04)
            self.ax.text(0.65, self.y, "•", fontsize=size, va="top")
            for ln in lines:
                self.ax.text(0.85, self.y, ln, fontsize=size, va="top")
                self.y += size * 0.0185
            self.y += 0.04
        self.y += 0.05

    def table(self, head: list[str], rows: list[list[str]], widths: list[float], size: float = 6.8) -> None:
        x0 = 0.6
        xs = [x0 + sum(widths[:i]) for i in range(len(widths))]
        wrap = [max(6, int(w / (size * 0.0086))) for w in widths]

        def draw(cells: list[str], head_row: bool) -> None:
            cols = [textwrap.wrap(c, wrap[i]) or [""] for i, c in enumerate(cells)]
            h = max(len(c) for c in cols) * size * 0.0175 + 0.08
            self.need(h)
            if head_row:
                self.ax.add_patch(plt.Rectangle((x0, self.y), sum(widths), h, color=NAVY))
            for i, c in enumerate(cols):
                for j, ln in enumerate(c):
                    self.ax.text(xs[i] + 0.04, self.y + 0.05 + j * size * 0.0175, ln, fontsize=size, va="top",
                                 color="white" if head_row else "black", fontweight="bold" if head_row else "normal")
            self.y += h
            self.ax.plot([x0, x0 + sum(widths)], [self.y, self.y], color="#bbbbbb", lw=0.4)

        draw(head, True)
        for r in rows:
            draw(r, False)
        self.y += 0.15

    def close(self) -> None:
        self.footer()
        self.save()

    def save(self) -> None:
        self.pdf.savefig(self.fig)
        import os
        if os.environ.get('DIARY_PNG'):
            self.fig.savefig(f"{os.environ['DIARY_PNG']}/p{self.n}.png", dpi=70)
        plt.close(self.fig)


def main() -> None:
    out = Path("outputs/UniGuard_work_diary.pdf")
    with PdfPages(out) as pdf:
        d = Doc(pdf)
        d.ax.text(0.6, d.y, "UniGuard: work diary", fontsize=20, fontweight="bold", color=NAVY, va="top")
        d.y += 0.45
        d.para("Unified, explainable surveillance framework combining three PSG College of Technology papers "
               "(violence detection, distress detection, suspicious-activity recognition). Daya, MCA, PSG Tech. "
               "Status as of 18 December 2026.", 9, gap=0.15)

        d.title("1. What has been done")
        d.bullets([
            "Data: RWF-2000 (2,000 clips; our train 1,344 / validation 256 carved by source group; official val used as the 400-clip test), "
            "RLVS (2,000 clips, own 70/15/15 split), UCF-Crime subset (video-level labels), UR Fall + GMDCSA24 + CAUCAFall (staged falls), "
            "MEVA school cameras (normal footage, CC BY 4.0), FER-2013 (emotion).",
            "Models: trained or fine-tuned five learned models (violence CATA, fine-tuned VideoMAE benchmark, per-person suspicious-activity CNN-LSTM, fall classifier, emotion CNN) plus rule-based posture detection. Heavy training ran on Kaggle GPUs.",
            "Pipeline: video -> YOLOv8-pose + DeepSORT person tracking -> three modules in parallel (violence, distress, suspicious activity) -> alert state machine (Normal / Potential / Critical) -> evidence (person-tagged clip, suspect image, Grad-CAM heatmap) -> Telegram and Streamlit dashboard.",
            "Realignment: after the first design drifted toward fall detection, the project was re-centred on the three papers. Emotion was left out of alerts (weak on our data); gender detection is deferred.",
            "False alarms: cut with a rule fixed beforehand (each module may fire on at most 5% of normal tuning clips). Normal clips with an alert 72% -> 12%; MEVA alerts 43 -> 3 per hour. Cost: lower recall (tables below). The final RWF-2000 test was run once and is in the performance table.",
            "Checks: explanations pass a deletion test; 112 unit tests pass; overnight retraining (11 violence models, an ensemble, new fall and person models) was evaluated and not adopted because none beat the current ones by rules set beforehand.",
        ])

        d.title("2. How the pieces fit together")
        d.bullets([
            "Shared front end: YOLOv8-pose detects each person (17 keypoints); DeepSORT gives persistent person IDs.",
            "Violence (paper 1): 5 s windows, 16 frames at 224x224; frozen-then-fine-tuned MobileNetV2 features -> BiLSTM with Context-Aware Temporal Attention (our reading of the paper's abstract, with a motion-energy embedding). Alerts on window scores; Grad-CAM shows where the model looked.",
            "Distress (paper 2): posture rules on keypoints (lying down held 3 s, hands covering face 2 s, raising hands 1 s; crouching off) plus a random-forest fall classifier on pose features (torso angle, drop speed, aspect ratio, ...).",
            "Suspicious activity (paper 3): per-person crops from the tracker -> MobileNetV2 features -> CNN-LSTM trained with multiple-instance learning on UCF-Crime video labels; Grad-CAM on the flagged person. The person who scored highest is named in the alert.",
            "Alerts: two-window persistence, hysteresis, 30 s cooldown, de-duplication. Attribution to a person is heuristic and labelled so. Evidence and Telegram messages include the clip, suspect image and heatmap.",
        ])

        d.new()
        d.title("3. Datasets: what each is and why we use it")
        d.table(["Dataset", "What it is", "Purpose in UniGuard", "How it is split / used"],
                [["RWF-2000", "2,000 real surveillance clips (5 s): fights vs non-fights, from public video.", "Main violence benchmark: trains and tests the violence models (paper 1's setting).", "1,344 train / 256 validation (carved by source group so no scene leaks); official 400-clip val folder used as the test set, scored once."],
                 ["RLVS (Real Life Violence Situations)", "2,000 clips of real-life fights and non-fights.", "Second violence dataset, to check paper 1's 97% claim and test generalisation.", "Own 70/15/15 split by file: 1,400 / 300 / 300."],
                 ["UCF-Crime (subset)", "Long surveillance videos of crimes (assault, burglary, fighting, robbery, shoplifting) and normal footage; labelled per video only.", "Trains and tests the per-person suspicious-activity model (paper 3) and supplies normal clips for false-alarm limits.", "410 train / 111 val / 197 test (authors' test list, scored once)."],
                 ["UR Fall + GMDCSA24", "Staged falls and everyday activities, filmed with a camera (230 clips used, 109 falls).", "Teach and tune fall and posture detection (paper 2's distress cues) because real distress footage is not available.", "Tuning clips (161) and leave-one-subject-out cross-validation. GMDCSA24 subjects 1 and 4 held out for the pose-rule test."],
                 ["CAUCAFall", "Staged falls plus look-alike activities (kneel, sit down, pick up object).", "Independent check that the fall classifier works on new people.", "Held out: 100 clips, scored once, never tuned on."],
                 ["UTD-MHAD and KTH", "Short clips of human actions (crouching, arm motions).", "Check the crouch and arm-motion posture rules on people the rules never saw.", "Held-out subjects, thresholds frozen first."],
                 ["MEVA (school cameras)", "Real, unscripted normal footage, CC BY 4.0 (0.67 h used).", "Measures false alarms on ordinary scenes, which no staged dataset can show.", "Never tuned on; alerts not hand-checked."],
                 ["FER-2013", "About 36,000 small face images in 7 emotion classes.", "Emotion cue from paper 2; trained but excluded from alerts because it did not separate distress on our clips.", "25,838 train / 2,871 val / 7,178 official test."],
                 ["ImageNet and Kinetics (pretraining only)", "Large general image and video collections.", "MobileNetV2 starts from ImageNet; VideoMAE starts from Kinetics. This gives the models general visual knowledge before our small datasets.", "Not used for testing."]],
                [1.2, 2.0, 2.0, 1.9])

        d.title("4. The models in plain words: why and what for")
        d.table(["Model", "What it does", "Why we use it", "Used for"],
                [["YOLOv8-pose + DeepSORT", "Finds every person in each frame with 17 body points and keeps a consistent ID per person.", "One shared front end gives all modules people and tracks, so alerts can name who.", "Feeds distress and suspicious modules; person tags on evidence."],
                 ["CATA: MobileNetV2 + BiLSTM + attention (paper 1)", "Turns 16 frames into features, reads them in time order, and weights the frames that matter most (attention).", "Violence is a pattern over time, not one frame; attention also shows which moments drove the decision.", "Live violence alerts; the attention timeline and Grad-CAM explain them."],
                 ["Baseline and fine-tuned variants", "Same network without attention, and with the image backbone also trained.", "Reproduce paper 1's comparison to see whether attention helps.", "Comparison only (CATA best on RWF val: AUC 0.912 vs 0.861 / 0.871)."],
                 ["VideoMAE (pretrained and fine-tuned)", "Large video transformer pretrained on Kinetics, tested as is and after fine-tuning on RWF.", "A strong outside reference, to show how our smaller model compares.", "Benchmark only; not in the live alert path."],
                 ["Per-person CNN-LSTM (paper 3)", "Scores each tracked person's crop sequence as suspicious or normal.", "Training labels exist only per video, so it learns which person-clips likely carry the crime (multiple-instance learning).", "Suspicious-activity alerts with a Grad-CAM heatmap on the flagged person."],
                 ["Fall classifier (random forest)", "Judges a fall from pose features such as torso angle, drop speed and body aspect ratio.", "Pose rules alone gave many false alarms; the forest was more precise on new people.", "Fall alerts (distress module)."],
                 ["Posture rules", "Plain thresholds on body points: lying down, crouching, hands over face, raising hands.", "Paper 2 uses posture cues; rules are transparent and need little data.", "Other distress alerts, with hold times to avoid brief false hits."],
                 ["Emotion CNN", "Classifies facial emotion.", "Paper 2's emotion cue.", "Trained and evaluated, not used in alerts."],
                 ["Alert state machine", "Turns window scores into Normal, Potential or Critical with persistence and cooldown.", "A single noisy score should not raise an alarm.", "Decides when Telegram and the dashboard are notified."],
                 ["Grad-CAM", "Highlights the image regions that pushed a model's score up.", "Makes alerts explainable, which is the project's main theme (paper 3).", "Heatmap in the evidence and dashboard."]],
                [1.45, 2.0, 2.0, 1.65])

        d.title("5. Model -> dataset -> train / test -> performance")
        d.para("Test = scored once on held-out data. 'Val' = used to choose epochs and thresholds, so optimistic. AUC = area under ROC; "
               "Acc = accuracy; P = precision; R = recall. Every number comes from a script output file (listed at the end).", 7.5)
        head = ["Model", "Dataset", "Train / validation", "Test set", "Performance"]
        wd = [1.35, 1.0, 1.35, 1.2, 2.17]
        rows = [
            ["Violence: BiLSTM heads on frozen MobileNetV2 (mean, attn, cata); 3 seeds each", "RWF-2000", "1,344 train / 256 val", "400 official-val clips (scored once)",
             "Test AUC mean 0.825, attn 0.822, cata 0.827 (ensemble 95% CI about 0.77 to 0.88); accuracy 0.74 to 0.75 at max-F1 threshold; recall 0.82 to 0.88. Variants statistically tied."],
            ["Violence, paper 1 reproduction: baseline / fine-tuned MobileNetV2-BiLSTM / CATA (live model: CATA)", "RWF-2000", "1,344 train / 256 val (epoch picked on val)", "400 official-val clips (final test, run once)",
             "Test AUC / acc at 0.5: baseline 0.830 / 0.750, fine-tuned 0.874 / 0.755, CATA 0.873 / 0.755 (CATA P 0.790, R 0.695). Val AUC was 0.861 / 0.871 / 0.912, so CATA fell 0.04 on test. At the live-style threshold 0.959: acc 0.745, P 0.895, R 0.555, false alarms 6.5%."],
            ["Same three variants", "RLVS", "1,400 train / 300 val (own split)", "300 test clips (scored once)",
             "Test acc: baseline 0.950, fine-tuned 0.977, CATA 0.957; AUC 0.997 / 0.998 / 0.999. Paper reports 97%. Variants not clearly separated."],
            ["Pretrained VideoMAE (lmazzon70), reference only", "RWF-2000", "None (zero-shot; its own training data is undocumented); threshold 0.985 from val", "400 official-val clips",
             "Val AUC 0.934, acc 0.902. Test AUC 0.886 (CI 0.841 to 0.927), acc 0.800, P 0.775, R 0.845."],
            ["VideoMAE fine-tuned on our split (benchmark, not live)", "RWF-2000", "1,344 train / 256 val, 10 epochs", "400 official-val clips (final test)",
             "Test AUC 0.990, acc 0.953, P 0.941, R 0.965, false alarms 6% at threshold 0.306 (val AUC 0.991). Far above CATA 0.873 and not a leak: only 9 of 400 test clips (2.25%) have a near-duplicate in train; AUC 0.990 without them. This model family was scored on this test set once before fine-tuning."],
            ["Suspicious activity: per-person CNN-LSTM (MIL)", "UCF-Crime subset", "410 train / 111 val videos", "197 test videos (authors' list, scored once)",
             "Suspicious-vs-normal AUC val 0.862, test 0.829. 6-class macro F1 0.30 (category naming unreliable). At the earlier threshold 0.840: test recall 0.66, false alarms 8%."],
            ["Suspicious activity: video-level CNN-LSTM (comparison)", "UCF-Crime subset", "442 train / 111 val", "197 test videos",
             "Test acc 0.640, macro F1 0.334; Normal one-vs-rest AUC 0.909; Fighting AUC 0.956 on only 5 videos."],
            ["Fall classifier (random forest on pose features)", "UR Fall + GMDCSA24 (230 clips: 109 falls)", "Leave-one-subject-out CV", "CAUCAFall (100 clips, held out)",
             "CV AUC 0.875 (logistic 0.840). Held-out: AUC 0.906, P 0.848, R 0.780, F1 0.813 (rule baseline F1 0.769, P 0.672, R 0.900)."],
            ["Posture rules (fall / crouch)", "GMDCSA24 subj. 1, 4; UTD-MHAD; KTH", "Thresholds tuned on separate tuning clips only", "Held-out subjects (frozen thresholds)",
             "Fall: P 0.62, R 0.94, F1 0.75 (69 clips). Crouch (UTD): P 0.64, R 0.64. Lying down (3 s hold, fall clips as proxy): P 0.74, R 0.42. Hands over face and raising hands: no example clips exist, so only false alarms (0.5%, 0.9% on ordinary activity) are measured."],
            ["Emotion CNN (MobileNetV2), not used in alerts", "FER-2013", "25,838 train / 2,871 val", "7,178 official test",
             "Test acc 0.672, macro F1 0.649. On our distress clips AUC 0.43, so excluded."],
        ]
        d.table(head, rows, wd)

        d.title("6. Live system: alert settings and what they cost")
        d.para("Thresholds were chosen on validation and tuning clips by one pre-set rule: each module fires on at most 5% of normal tuning clips. "
               "The 10% budget is now live (switched on after the final test); 5% was the strict setting. Tuning-clip numbers are optimistic.", 7.5)
        d.table(["Module", "Setting", "Recall at 5% budget (strict)", "Recall at 10% budget (live)", "Before tuning"],
                [["Violence (RWF val, 145 fights / 111 non-fights)", "Potential threshold 0.959 (10%: 0.691)", "70% recall, 4.5% false alarms", "79% recall, 14% false alarms", "88% recall, 19% false alarms"],
                 ["Fall classifier (leave-one-subject-out)", "Threshold 0.841 (10%: 0.796)", "38% recall, 5% false alarms", "52% recall, 10% false alarms", "91% recall, 33% false alarms"],
                 ["Suspicious activity (UCF val)", "Threshold 0.976 (10%: 0.965)", "41% recall, 0% false alarms", "52% recall, 3% false alarms", "68% recall, 5% false alarms"]],
                [1.9, 1.5, 1.35, 1.35, 0.97])
        d.table(["Replay of the real alert code", "Normal tuning clips with an alert", "Fall clips with an alert", "MEVA alerts (0.67 h, not tuned on)"],
                [["Before tuning", "72%", "100%", "29 alerts (43 per hour)"],
                 ["5% budget (strict, used in the final test)", "12%", "72%", "2 alerts (3.0 per hour)"],
                 ["10% budget (live now)", "19%", "87%", "3 alerts (4.5 per hour)"]], [2.0, 1.9, 1.5, 1.7])

        d.title("7. Explainability and speed")
        d.bullets([
            "Attention deletion test (120 RWF validation fight clips): removing the top-3 attended frames lowers the violence logit by 1.03, vs 0.05 for random frames (difference 0.98, CI 0.80 to 1.19).",
            "Grad-CAM deletion test: greying the top-20% heatmap area lowers the logit by 2.17, vs 0.91 for a random rectangle (difference 1.26, CI 0.88 to 1.65).",
            "Limitation: violence Grad-CAM does not localise the fighters in crowds; the pipeline names nobody if no one is tracked for a third of the window.",
            "Speed on a MacBook Air M4 with all modules: about 4 to 5 fps on 720p video. Not real time.",
        ])

        d.title("8. Overnight experiments (nothing adopted; rules set before results)")
        d.table(["Experiment", "Result", "Decision"],
                [["Violence retraining, 11 models (more augmentation; + RLVS; + RLVS and UCF normals)", "RWF val AUC means: current 0.912, stronger aug 0.899, + RLVS 0.867, + RLVS and UCF normals 0.873. RLVS test AUC 0.92 with RWF-only training vs 0.999 when RLVS is mixed in.", "Not adopted"],
                 ["3-model ensemble (declared in advance)", "AUC 0.906, recall 0.75, false alarms 0.126", "Not adopted"],
                 ["Fall model with motion features", "Recall at 5% false alarms 38% -> 44%, under the 10-point bar", "Not adopted"],
                 ["Suspicious: normal-vs-suspicious model", "Cross-validation recall 63% vs 54%, but 27% vs 41% at the live budget", "Rejected"]],
                [2.4, 3.5, 1.2])

        d.title("9. Honest limits and what is left")
        d.bullets([
            "Our violence accuracy on RWF-2000 (test accuracy about 0.75 for the BiLSTM heads; CATA val accuracy 0.84) is below the roughly 94% published for RWF-2000, and below paper 1's 97% on RLVS (we got 0.957 on our own RLVS split). Only paper 1's abstract was available, so CATA is our interpretation.",
            "Suspicious-activity categories are unreliable (6-class macro F1 about 0.3); UCF test has only 3 Assault, 5 Fighting and 5 Robbery videos. Falls have few subjects.",
            "MEVA false-alarm numbers come from 8 clips and were not hand-checked. Fall and tuning-clip results are tuned-on and optimistic.",
            "Whole-system final test on RWF-2000 (400 clips, run once, strict 5% settings): any alert acc 0.755, recall 0.69, false alarms 18%; violence alerts alone recall 0.555, false alarms 6.5%; suspicious recall 0.475, false alarms 13.5%; distress recall 0.01 (fights are not distress, false alarms 2.5%). The 10% settings were switched on afterwards and are not covered by this test.",
            "VideoMAE (0.990 AUC) is far above CATA (0.873) and the near-duplicate check found no material leak; as a confirmation of CATA alerts it cut false alarms but cost 6.7 points of recall on RLVS (limit 5), so it is off. Left out: gender detection (skipped on ethical and accuracy grounds). Next: report and slides.",
        ])
        d.para("Sources: outputs/results/{e1_test_summary, e2_videomae_summary, e3_ucf, e4_person_crime, e4_person_live_threshold, fall_classifier_cv, fall_heldout_cauca, pose_rules_heldout, emotion_fer2013, alarm_tuning, alarm_budget_sweep, alarm_replay_*, faithfulness, speed}.json; "
               "cache/kaggle_runs/cata-rwf/out/cata_rwf.json; cache/kaggle_runs/cata-rlvs2/out/cata_rlvs.json; outputs/results/finetune_history.json.", 6.8)
        d.close()
    print(out)


if __name__ == "__main__":
    main()

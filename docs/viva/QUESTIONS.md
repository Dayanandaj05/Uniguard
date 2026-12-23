# 25 likely questions, with honest answers

1. **What is the contribution?** Integration: three behaviour types in one explainable, live pipeline on a laptop, with
   evidence per alert and measured errors. No new algorithm is claimed.
2. **Violence went from 75% to 96%. What changed?** The model. The 75% is paper 1's design (MobileNetV2-BiLSTM with
   attention). The 96% is a VideoMAE video transformer, pretrained on Kinetics and fine-tuned on RWF-2000 training
   clips. Same 400 test clips.
3. **Did the context-aware attention (CATA) cause the gain?** No. CATA is not in the 96% model at all. On the same test
   set CATA (AUC 0.873) was no better than the same network without it (0.874).
4. **Was CATA useful anywhere?** On validation it scored higher (AUC 0.912 against 0.871, one seed, epoch picked on
   validation). On the test set the difference did not hold.
5. **Is the 96% on unseen data?** The model never trained on those clips, but the RWF-2000 test set had been read
   several times before (16, 18, 20 and 23 Dec). It is not a fresh test.
6. **Is there leakage?** 15 test clips share content with training clips (the dataset has duplicates across its
   split). Without them accuracy is 95.8% instead of 96.0%.
7. **Is it better than the published 94%?** One dataset, one read, a reused test set: we do not claim that.
8. **Why is paper 1's 97% so much higher than your reproduction?** It is reported on RLVS; our 75% is on RWF-2000
   surveillance footage. Our own RLVS split gives about 96%; the splits differ.
9. **How good is fall detection really?** Judged in 5-second windows as the camera view does: 66% of falls caught with
   28% false alarms on CAUCAFall (100 clips). Judged on whole clips the same model gives 60% and 6%.
10. **Why two numbers for falls?** A 10-second clip has about three windows; any one of them can raise an alert, so both
    catches and false alarms go up. The windowed figure is what a user would see.
11. **You had a 96% fall model. Why not use it?** That was leave-one-subject-out in the same rooms. On normal
    surveillance footage it flagged 106 of 136 people.
12. **Did you try to fix that?** Yes, with real footage as negatives, a quality check and a confirmation over time.
    The best candidate had 4% false alarms but caught only 32%, so the rule said keep the live model.
13. **How many false alarms per hour?** On 0.67 h of normal footage: no violence or fall alarms, 2 posture alerts
    (3 an hour) and 2 suspicious "watch" marks (3 an hour). That is little footage: 0 in 0.67 h is compatible with
    about 4.5 an hour.
14. **Is it real time?** For one 720p camera with few people: decision 0.7 s (95th percentile) after a window ends.
    Crowded scenes are slower; in one crowded video tracking dropped 22% of frames.
15. **How long after a fight starts is the alert?** Violence needs two windows in a row: up to about 5 s plus the delay.
16. **How does suspicious detection perform?** About half of crime videos caught (52% recall, 2.5% false alarms on 111
    validation videos). So it only says "watch".
17. **Who is the person named in an alert?** For violence, a guess from where people moved. In a crowd it may name
    nobody or the wrong person. It is labelled "heuristic attribution".
18. **Does it recognise faces or gender?** No. No face recognition or identity. Gender was left out on purpose.
19. **What happens if the camera stops?** The screen says offline, frozen, black or late; it never shows normal. It
    reconnects by itself.
20. **Does the operator's "false alarm" button improve the model?** No. It is only recorded.
21. **Where does the data go?** Everything stays on the laptop. Telegram is a dry run unless switched on.
22. **What data did you use?** RWF-2000, UCF-Crime, UR Fall, GMDCSA24, Le2i, CAUCAFall, MEVA normal footage, RLVS.
    Public and mostly staged; none from this campus.
23. **What would you do next?** Film falls and normal movement on the real camera, set thresholds per camera, label
    more normal footage, and test on a camera for days.
24. **What are the main limitations?** One camera, one laptop; public or staged data; reused test sets; weak fall and
    suspicious results; short false-alarm footage; not tested on a real webcam or IP camera by the build.
25. **Can it be deployed?** No. It is a prototype that shows alerts to a person, who decides.
